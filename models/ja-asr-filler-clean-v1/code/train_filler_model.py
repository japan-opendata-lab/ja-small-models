#!/usr/bin/env python3
"""第13号 ja-asr-filler-clean-v1 パイロット学習・dev 評価スクリプト（両ベース共通）。

注意:
- 封印テスト (data/pilot/sealed-test.jsonl) には一切アクセスしない。
- 各エポック終了時に dev.jsonl で評価し、SPEC-v1.md §4 の指標を算出して
  最良エポックを final/ へ保存する。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_metrics as em  # noqa: E402
import offsets_util as ou  # noqa: E402


class FillerDataset(Dataset):
    """フィラー・繰り返し・言い直し除去用 7 クラス BIO データセット。"""

    def __init__(
        self,
        path: Path,
        tok,
        max_len: int = 256,
        verify_n: int = 200,
    ) -> None:
        self.rows: List[dict] = []
        self.raw_rows: List[dict] = []
        self.offsets_list: List[List[Tuple[int, int]]] = []
        self.truncated_count = 0

        with open(path, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                enc, offsets = ou.encode_with_offsets(tok, r["input_text"], max_len=max_len)
                if idx < verify_n:
                    ref = tok(r["input_text"], truncation=True, max_length=max_len)
                    assert enc["input_ids"] == ref["input_ids"], (
                        f"input_ids 不一致 (row={idx}, id={r.get('id')}): "
                        f"{enc['input_ids'][:20]} != {ref['input_ids'][:20]}"
                    )
                non_empty_ends = [b for a, b in offsets if b > a]
                if r["input_text"] and (not non_empty_ends or max(non_empty_ends) < len(r["input_text"].rstrip())):
                    self.truncated_count += 1

                labels = ou.align_spans_to_tokens(r["input_text"], offsets, r["spans"])
                enc["labels"] = labels
                self.rows.append(enc)
                self.raw_rows.append(r)
                self.offsets_list.append(offsets)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        return self.rows[i]


def collate_fn(batch: List[dict], pad_id: int) -> dict:
    """動的パディング付きミニバッチ生成。"""
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, attn, labels = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad_n = maxlen - n
        input_ids.append(b["input_ids"] + [pad_id] * pad_n)
        attn.append(b["attention_mask"] + [0] * pad_n)
        labels.append(b["labels"] + [-100] * pad_n)
    out = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
    if "token_type_ids" in batch[0]:
        out["token_type_ids"] = torch.tensor(
            [b["token_type_ids"] + [0] * (maxlen - len(b["token_type_ids"])) for b in batch],
            dtype=torch.long,
        )
    return out


@torch.no_grad()
def predict_logits(
    model,
    dataset: FillerDataset,
    pad_id: int,
    batch_size: int = 32,
    device: str = "cuda",
) -> Tuple[List[np.ndarray], float]:
    """データセット全件のトークンロジット列（各行 [seq_len, 7]）と所要秒数を返す。"""
    model.eval()
    t0 = time.time()
    all_logits: List[np.ndarray] = []
    n = len(dataset)
    for start in range(0, n, batch_size):
        batch = [dataset[i] for i in range(start, min(n, start + batch_size))]
        feed = collate_fn(batch, pad_id=pad_id)
        feed.pop("labels", None)
        feed = {k: v.to(device) for k, v in feed.items()}
        logits = model(**feed).logits.detach().cpu().numpy()
        for bi, b in enumerate(batch):
            seq_len = len(b["input_ids"])
            all_logits.append(logits[bi, :seq_len, :])
    return all_logits, time.time() - t0


def logits_to_masks(
    raw_rows: List[dict],
    offsets_list: List[List[Tuple[int, int]]],
    logits_list: List[np.ndarray],
    o_bias: float = 0.0,
) -> List[List[int]]:
    """O クラスバイアスを適用した argmax から文字削除マスク列を復元する。"""
    masks: List[List[int]] = []
    for row, offs, lg in zip(raw_rows, offsets_list, logits_list):
        if o_bias != 0.0:
            lg = lg.copy()
            lg[:, 0] += o_bias
        pred_ids = lg.argmax(axis=-1).tolist()
        masks.append(ou.token_preds_to_char_mask(len(row["input_text"]), offs, pred_ids))
    return masks


def selection_score(metrics: dict) -> float:
    """エポック最良モデル選定スコア（誤除去を抑えつつフィラー・言い直し・繰り返しを高く評価）。"""
    return (
        metrics["filler_span_exact_recall"]
        + metrics["repair_span_exact_accuracy"]
        + 0.5 * metrics["repeat_span_exact_recall"]
        - 0.05 * metrics["clean_false_delete_chars_per_1000"]
        - 0.03 * metrics["noisy_keep_false_delete_chars_per_1000"]
    )


class EpochDevCallback(TrainerCallback):
    """エポックごとに dev 評価を実行し最良モデルの重みを追跡・保存する。"""

    def __init__(self, model, tok, dev_ds: FillerDataset, final_dir: Path, device: str) -> None:
        self.model_ref = model
        self.tok = tok
        self.dev_ds = dev_ds
        self.final_dir = final_dir
        self.device = device
        self.best_score = -1e9
        self.best_epoch = 0
        self.history: List[dict] = []

    def on_epoch_end(self, args, state, control, **kwargs):
        ep = int(round(state.epoch or 0))
        logits_list, eval_sec = predict_logits(
            self.model_ref, self.dev_ds, pad_id=self.tok.pad_token_id, batch_size=32, device=self.device
        )
        masks = logits_to_masks(self.dev_ds.raw_rows, self.dev_ds.offsets_list, logits_list, o_bias=0.0)
        m = em.evaluate_char_masks(self.dev_ds.raw_rows, masks, max_examples_per_kind=3)
        sc = selection_score(m)
        rec = {
            "epoch": ep,
            "eval_sec": round(eval_sec, 3),
            "selection_score": round(sc, 6),
            "clean_fp_per_1000": m["clean_false_delete_chars_per_1000"],
            "noisy_keep_fp_per_1000": m["noisy_keep_false_delete_chars_per_1000"],
            "filler_exact_recall": m["filler_span_exact_recall"],
            "repeat_exact_recall": m["repeat_span_exact_recall"],
            "repair_exact_acc": m["repair_span_exact_accuracy"],
            "char_f1": m["char_level"]["f1"],
        }
        self.history.append(rec)
        print(f"[epoch {ep}] {json.dumps(rec, ensure_ascii=False)}", flush=True)
        if sc > self.best_score:
            self.best_score = sc
            self.best_epoch = ep
            self.final_dir.mkdir(parents=True, exist_ok=True)
            self.model_ref.save_pretrained(self.final_dir)
            self.tok.save_pretrained(self.final_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--train", default="data/pilot/train.jsonl")
    ap.add_argument("--dev", default="data/pilot/dev.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # 封印テスト誤読込防止ガード
    for p_str in (args.train, args.dev):
        if "sealed" in Path(p_str).name.lower():
            raise RuntimeError(f"封印テストファイルは入力禁止です: {p_str}")

    set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_dir = out_dir / "final"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== 学習開始: base={args.base}, device={device}, out={out_dir} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base)
    cfg = AutoConfig.from_pretrained(
        args.base,
        num_labels=len(ou.LABELS),
        id2label=ou.ID2LABEL,
        label2id=ou.LABEL2ID,
    )
    model = AutoModelForTokenClassification.from_pretrained(
        args.base, config=cfg
    ).to(device)

    train_ds = FillerDataset(Path(args.train), tok, max_len=args.max_len, verify_n=200)
    dev_ds = FillerDataset(Path(args.dev), tok, max_len=args.max_len, verify_n=2000)
    print(
        f"データセット読込完了: train={len(train_ds)} (trunc={train_ds.truncated_count}), "
        f"dev={len(dev_ds)} (trunc={dev_ds.truncated_count})",
        flush=True,
    )

    cb = EpochDevCallback(model, tok, dev_ds, final_dir=final_dir, device=device)

    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=32,
        warmup_steps=0.1,
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp16=(device == "cuda"),
        logging_steps=100,
        save_strategy="no",
        eval_strategy="no",
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=lambda b: collate_fn(b, pad_id=tok.pad_token_id),
        callbacks=[cb],
    )

    t0 = time.time()
    train_res = trainer.train()
    train_sec = time.time() - t0

    # 最良モデルを読み直して dev 最終評価（バイアス 0.0）を確定保存
    best_model = AutoModelForTokenClassification.from_pretrained(final_dir).to(device)
    logits_list, eval_sec = predict_logits(
        best_model, dev_ds, pad_id=tok.pad_token_id, batch_size=32, device=device
    )
    masks = logits_to_masks(dev_ds.raw_rows, dev_ds.offsets_list, logits_list, o_bias=0.0)
    dev_eval = em.evaluate_char_masks(dev_ds.raw_rows, masks, max_examples_per_kind=8)

    total_dev_chars = sum(len(r["input_text"]) for r in dev_ds.raw_rows)
    param_count = sum(p.numel() for p in best_model.parameters())
    final_bytes = sum(p.stat().st_size for p in final_dir.iterdir() if p.is_file())

    summary = {
        "base_model": args.base,
        "device": device,
        "params": int(param_count),
        "final_dir_bytes": int(final_bytes),
        "train_rows": len(train_ds),
        "dev_rows": len(dev_ds),
        "train_truncated": train_ds.truncated_count,
        "dev_truncated": dev_ds.truncated_count,
        "epochs": args.epochs,
        "best_epoch": cb.best_epoch,
        "train_sec": round(train_sec, 2),
        "train_loss": round(float(train_res.training_loss), 5),
        "eval_sec": round(eval_sec, 3),
        "eval_chars_per_sec": round(total_dev_chars / max(eval_sec, 1e-6), 1),
        "epoch_history": cb.history,
        "dev_metrics_unbiased": dev_eval,
    }
    (out_dir / "dev_eval.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"=== 完了: best_epoch={cb.best_epoch}, train_sec={train_sec:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
