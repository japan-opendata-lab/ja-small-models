#!/usr/bin/env python3
"""第13号 ja-asr-filler-clean-v1: dev.jsonl のみを用いた O ロジットバイアス調整と勝者選定。

注意:
- 封印テスト (data/pilot/sealed-test.jsonl) には一切アクセスしない。
- 両候補モデルの final/ について O クラスへの加算バイアス b_O in [0.0, 4.0] を探索し、
  SPEC-v1.md の基準に沿って勝者 1 本を決定する。
- 勝者モデルの classifier.bias[0] に b_O* を直接焼き込み runs/winner/final-baked/ を作成し、
  生 argmax 出力がバイアス適用済み出力と dev 上で完全一致することを検証する。
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_metrics as em  # noqa: E402
import offsets_util as ou  # noqa: E402
import train_filler_model as tfm  # noqa: E402


def tune_o_bias_on_dev(
    model_dir: Path,
    dev_path: Path,
    device: str,
) -> Tuple[dict, List[dict]]:
    """dev.jsonl 上で O ロジットバイアスを探索し最適値と全候補結果を返す。"""
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device)
    dev_ds = tfm.FillerDataset(dev_path, tok, max_len=256, verify_n=0)

    logits_list, eval_sec = tfm.predict_logits(
        model, dev_ds, pad_id=tok.pad_token_id, batch_size=32, device=device
    )

    # 粗探索 0.0..8.0 (0.25刻み) + 細密探索（0.05刻み）
    coarse_grid = [round(x * 0.25, 2) for x in range(33)]
    grid_results: List[dict] = []

    def _eval_bias(b: float) -> dict:
        masks = tfm.logits_to_masks(dev_ds.raw_rows, dev_ds.offsets_list, logits_list, o_bias=b)
        m = em.evaluate_char_masks(dev_ds.raw_rows, masks, max_examples_per_kind=5)
        utility = (
            m["filler_span_exact_recall"]
            + m["repair_span_exact_accuracy"]
            + 0.5 * m["repeat_span_exact_recall"]
            - 0.04 * m["noisy_keep_false_delete_chars_per_1000"]
        )
        return {
            "o_bias": b,
            "utility": round(utility, 6),
            "clean_fp_per_1000": m["clean_false_delete_chars_per_1000"],
            "noisy_keep_fp_per_1000": m["noisy_keep_false_delete_chars_per_1000"],
            "filler_exact_recall": m["filler_span_exact_recall"],
            "repeat_exact_recall": m["repeat_span_exact_recall"],
            "repair_exact_acc": m["repair_span_exact_accuracy"],
            "clean_intact_rate": m["clean_intact_rate"],
            "char_f1": m["char_level"]["f1"],
            "char_f05": m["char_level"]["f05"],
            "all_gates_passed_on_dev": m["all_gates_passed"],
            "_full": m,
        }

    for b in coarse_grid:
        grid_results.append(_eval_bias(b))

    # 厳格目標 (clean_fp <= 0.5 and noisy_keep_fp <= 1.5) を満たす最高ユーティリティ中心に細密探索
    strict_cands = [
        r for r in grid_results
        if r["clean_fp_per_1000"] <= 0.5 and r["noisy_keep_fp_per_1000"] <= 1.5
    ]
    if strict_cands:
        center = max(strict_cands, key=lambda r: r["utility"])["o_bias"]
    else:
        gate_cands = [r for r in grid_results if r["all_gates_passed_on_dev"]]
        if gate_cands:
            center = max(gate_cands, key=lambda r: r["utility"])["o_bias"]
        else:
            # 正常文誤除去最小化を最優先
            center = min(
                grid_results,
                key=lambda r: (r["clean_fp_per_1000"], -r["utility"]),
            )["o_bias"]

    fine_biases = sorted(
        {
            round(max(0.0, min(8.0, center + d_i * 0.05)), 2)
            for d_i in range(-8, 9)
        }
    )
    seen_b = {r["o_bias"] for r in grid_results}
    for b in fine_biases:
        if b not in seen_b:
            grid_results.append(_eval_bias(b))
            seen_b.add(b)
    grid_results.sort(key=lambda r: r["o_bias"])

    # 最終選択：1) strict_cands (clean<=0.5 & noisy<=1.5) 最良 utility
    #          2) gate_cands (dev 4ゲート通過) 最良 utility
    #          3) clean_fp 最小 + utility 最大
    strict_all = [
        r for r in grid_results
        if r["clean_fp_per_1000"] <= 0.5 and r["noisy_keep_fp_per_1000"] <= 1.5
    ]
    gate_all = [r for r in grid_results if r["all_gates_passed_on_dev"]]
    if strict_all:
        best = max(strict_all, key=lambda r: r["utility"])
    elif gate_all:
        best = max(gate_all, key=lambda r: r["utility"])
    else:
        best = min(
            grid_results,
            key=lambda r: (
                max(0.0, r["clean_fp_per_1000"] - 1.0) * 10.0 + max(0.0, r["noisy_keep_fp_per_1000"] - 2.0) * 5.0,
                -r["utility"],
            ),
        )

    slim_grid = [{k: v for k, v in r.items() if k != "_full"} for r in grid_results]
    return best, slim_grid


def bake_bias_and_verify(
    src_model_dir: Path,
    baked_dir: Path,
    o_bias: float,
    dev_path: Path,
    device: str,
) -> dict:
    """classifier.bias[0] に o_bias を直接加算して保存し、dev 上での完全一致を検証する。"""
    if baked_dir.exists():
        shutil.rmtree(baked_dir)
    baked_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(src_model_dir)
    model_orig = AutoModelForTokenClassification.from_pretrained(src_model_dir).to(device)
    model_orig.eval()

    model_baked = AutoModelForTokenClassification.from_pretrained(src_model_dir).to(device)
    with torch.no_grad():
        assert hasattr(model_baked, "classifier") and model_baked.classifier.bias is not None
        model_baked.classifier.bias[0] += float(o_bias)
    model_baked.eval()

    model_baked.save_pretrained(baked_dir)
    tok.save_pretrained(baked_dir)

    # 再読み込みして生 argmax と元モデル+バイアス加算が完全一致するか検証
    model_reloaded = AutoModelForTokenClassification.from_pretrained(baked_dir).to(device)
    dev_ds = tfm.FillerDataset(dev_path, tok, max_len=256, verify_n=0)

    logits_orig, _ = tfm.predict_logits(model_orig, dev_ds, tok.pad_token_id, batch_size=32, device=device)
    logits_baked, _ = tfm.predict_logits(model_reloaded, dev_ds, tok.pad_token_id, batch_size=32, device=device)

    masks_orig = tfm.logits_to_masks(dev_ds.raw_rows, dev_ds.offsets_list, logits_orig, o_bias=o_bias)
    masks_baked = tfm.logits_to_masks(dev_ds.raw_rows, dev_ds.offsets_list, logits_baked, o_bias=0.0)

    max_diff = max(
        float(np.max(np.abs((lo + np.array([o_bias, 0, 0, 0, 0, 0, 0], dtype=np.float32)) - lb)))
        for lo, lb in zip(logits_orig, logits_baked)
    )
    mask_exact_rows = sum(1 for mo, mb in zip(masks_orig, masks_baked) if mo == mb)
    assert mask_exact_rows == len(dev_ds), f"バイアス焼き込み検証不一致: {mask_exact_rows} != {len(dev_ds)}"

    return {
        "baked_dir": str(baked_dir).replace("\\", "/"),
        "o_bias_baked": float(o_bias),
        "dev_rows_verified": len(dev_ds),
        "mask_exact_match_rows": int(mask_exact_rows),
        "max_logit_diff": round(max_diff, 8),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="data/pilot/dev.jsonl")
    ap.add_argument("--bert-run", default="runs/pilot-bert-v3")
    ap.add_argument("--char-run", default="runs/pilot-bert-char-v3")
    ap.add_argument("--winner-dir", default="runs/winner/final-baked")
    ap.add_argument("--out", default="eval/dev_comparison.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev_path = Path(args.dev)

    candidates = [
        ("bert-base-japanese-v3", Path(args.bert_run) / "final"),
        ("bert-base-japanese-char-v3", Path(args.char_run) / "final"),
    ]

    results: Dict[str, dict] = {}
    for name, mdir in candidates:
        print(f"=== dev バイアス調整中: {name} ({mdir}) ===", flush=True)
        best, grid = tune_o_bias_on_dev(mdir, dev_path, device=device)
        best_clean = {k: v for k, v in best.items() if k != "_full"}
        results[name] = {
            "model_dir": str(mdir).replace("\\", "/"),
            "best_tuned": best_clean,
            "best_full_metrics": best["_full"],
            "grid": grid,
        }
        print(f"  -> best {name}: {json.dumps(best_clean, ensure_ascii=False)}", flush=True)

    # 勝者選定（4ゲート通過有無 → utility 最大、同水準なら誤除去率最小）
    def rank_key(item):
        name, info = item
        b = info["best_tuned"]
        passed = 1 if b["all_gates_passed_on_dev"] else 0
        penalty = max(0.0, b["clean_fp_per_1000"] - 1.0) * 10.0 + max(0.0, b["noisy_keep_fp_per_1000"] - 2.0) * 5.0
        return (passed, -penalty, b["utility"], -b["clean_fp_per_1000"])

    winner_name, winner_info = max(results.items(), key=rank_key)
    winner_src_dir = Path(winner_info["model_dir"])
    winner_bias = winner_info["best_tuned"]["o_bias"]

    print(f"=== 勝者確定: {winner_name} (o_bias={winner_bias}) ===", flush=True)
    bake_info = bake_bias_and_verify(
        winner_src_dir, Path(args.winner_dir), winner_bias, dev_path, device=device
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dev_path": str(dev_path).replace("\\", "/"),
        "winner_name": winner_name,
        "winner_source_dir": str(winner_src_dir).replace("\\", "/"),
        "winner_o_bias": winner_bias,
        "bake_verification": bake_info,
        "candidates": {
            k: {
                "model_dir": v["model_dir"],
                "best_tuned": v["best_tuned"],
                "best_full_metrics": v["best_full_metrics"],
                "grid": v["grid"],
            }
            for k, v in results.items()
        },
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"保存完了: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
