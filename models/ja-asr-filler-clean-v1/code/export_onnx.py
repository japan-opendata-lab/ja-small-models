#!/usr/bin/env python3
"""第13号 ja-asr-filler-clean-v1: 勝者モデル (runs/winner/final-baked) を
単一自己完結 FP32 ONNX (onnx/model_fp32.onnx) へ書き出し、CPU 等価性と推論速度を検証する。
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import List

# 出力先ディレクトリ onnx/ が onnx パッケージをシャドーイングしないよう CWD を除外
_CWD = str(Path.cwd().resolve())
sys.path = [p for p in sys.path if p not in ("", ".") and str(Path(p).resolve()) != _CWD]

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import transformers
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offsets_util as ou  # noqa: E402


def prepare_temp_source_dir(src_model_dir: str, tmp_src_dir: str) -> None:
    """元の final-baked を変更せず、ONNX 書き出し用の一時読込ディレクトリを作る。"""
    src = Path(src_model_dir)
    dst = Path(tmp_src_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if not item.is_file():
            continue
        if item.name == "config.json":
            cfg = json.loads(item.read_text(encoding="utf-8"))
            cfg["use_cache"] = False
            cfg["attn_implementation"] = "eager"
            (dst / "config.json").write_text(
                json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            shutil.copy2(item, dst / item.name)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="runs/winner/final-baked")
    ap.add_argument("--out-dir", default="onnx")
    ap.add_argument("--dev", default="data/pilot/dev.jsonl")
    ap.add_argument("--bench-out", default="eval/onnx_bench.json")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--verify-n", type=int, default=100)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model_fp32.onnx"

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_src = Path(tmp_root) / "src"
        tmp_exp = Path(tmp_root) / "exp"
        tmp_exp.mkdir(parents=True, exist_ok=True)
        prepare_temp_source_dir(args.model_dir, str(tmp_src))

        cfg = AutoConfig.from_pretrained(str(tmp_src))
        cfg.attn_implementation = "eager"
        cfg.use_cache = False
        assert cfg.model_type == "bert", f"Unexpected model_type: {cfg.model_type}"

        tok = AutoTokenizer.from_pretrained(str(tmp_src))
        model = AutoModelForTokenClassification.from_pretrained(
            str(tmp_src),
            config=cfg,
            attn_implementation="eager",
            dtype=torch.float32,
        )
        model.eval()

        sample_enc = tok("えーと明日の会議は十時いや十一時から開始します。", return_tensors="pt")
        input_ids = sample_enc["input_ids"]
        attention_mask = sample_enc["attention_mask"]
        token_type_ids = sample_enc.get("token_type_ids", torch.zeros_like(input_ids))

        raw_onnx = tmp_exp / "model.onnx"
        with torch.no_grad():
            torch.onnx.export(
                model,
                (input_ids, attention_mask, token_type_ids),
                str(raw_onnx),
                dynamo=False,
                opset_version=args.opset,
                do_constant_folding=True,
                export_params=True,
                input_names=["input_ids", "attention_mask", "token_type_ids"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "sequence_length"},
                    "attention_mask": {0: "batch_size", 1: "sequence_length"},
                    "token_type_ids": {0: "batch_size", 1: "sequence_length"},
                    "logits": {0: "batch_size", 1: "sequence_length"},
                },
            )

        assert raw_onnx.exists(), f"書き出し後の {raw_onnx} が見つかりません"
        onnx_model = onnx.load(str(raw_onnx), load_external_data=True)
        onnx.checker.check_model(onnx_model)
        onnx.save_model(onnx_model, str(fp32_path), save_as_external_data=False)

    assert not (out_dir / "model_fp32.onnx_data").exists()
    assert not (out_dir / "model.onnx_data").exists()
    t_export = time.time() - t0

    # CPUExecutionProvider でロード＋動的軸疎通テスト＋PyTorch等価性・速度計測
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]

    for test_len in (12, 37, 128):
        feed = {
            "input_ids": np.ones((1, test_len), dtype=np.int64),
            "attention_mask": np.ones((1, test_len), dtype=np.int64),
            "token_type_ids": np.zeros((1, test_len), dtype=np.int64),
        }
        out_arr = sess.run(None, feed)[0]
        assert out_arr.shape == (1, test_len, len(ou.LABELS)), f"Unexpected ONNX shape: {out_arr.shape}"

    # PyTorch (CPU FP32) と ONNX Runtime (CPU) の dev 先頭 N 件で比較
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    pt_model = AutoModelForTokenClassification.from_pretrained(args.model_dir, dtype=torch.float32)
    pt_model.eval()

    dev_rows = [json.loads(l) for l in open(args.dev, encoding="utf-8")][:args.verify_n]
    max_logit_diff = 0.0
    text_exact_matches = 0
    total_chars = 0

    # ウォームアップ
    w_enc, _ = ou.encode_with_offsets(tok, dev_rows[0]["input_text"], max_len=256)
    w_feed = {
        "input_ids": np.array([w_enc["input_ids"]], dtype=np.int64),
        "attention_mask": np.array([w_enc["attention_mask"]], dtype=np.int64),
        "token_type_ids": np.array([w_enc.get("token_type_ids", [0] * len(w_enc["input_ids"]))], dtype=np.int64),
    }
    sess.run(None, w_feed)

    t_ort_start = time.time()
    for row in dev_rows:
        txt = row["input_text"]
        total_chars += len(txt)
        enc, offsets = ou.encode_with_offsets(tok, txt, max_len=256)
        ids_np = np.array([enc["input_ids"]], dtype=np.int64)
        mask_np = np.array([enc["attention_mask"]], dtype=np.int64)
        tti_np = np.array([enc.get("token_type_ids", [0] * len(enc["input_ids"]))], dtype=np.int64)

        ort_logits = sess.run(
            None,
            {"input_ids": ids_np, "attention_mask": mask_np, "token_type_ids": tti_np},
        )[0][0]

        with torch.no_grad():
            pt_kwargs = {
                "input_ids": torch.from_numpy(ids_np),
                "attention_mask": torch.from_numpy(mask_np),
            }
            if "token_type_ids" in tok.model_input_names:
                pt_kwargs["token_type_ids"] = torch.from_numpy(tti_np)
            pt_logits = pt_model(**pt_kwargs).logits[0].numpy()

        diff = float(np.max(np.abs(ort_logits - pt_logits)))
        if diff > max_logit_diff:
            max_logit_diff = diff

        ort_mask = ou.token_preds_to_char_mask(len(txt), offsets, ort_logits.argmax(axis=-1).tolist())
        pt_mask = ou.token_preds_to_char_mask(len(txt), offsets, pt_logits.argmax(axis=-1).tolist())
        if ou.apply_char_mask(txt, ort_mask) == ou.apply_char_mask(txt, pt_mask):
            text_exact_matches += 1
    # 純粋 ONNX CPU 単文推論の計測（PyTorch 負荷を除外した単独計測）
    ort_only_t0 = time.time()
    for row in dev_rows:
        enc, _ = ou.encode_with_offsets(tok, row["input_text"], max_len=256)
        sess.run(
            None,
            {
                "input_ids": np.array([enc["input_ids"]], dtype=np.int64),
                "attention_mask": np.array([enc["attention_mask"]], dtype=np.int64),
                "token_type_ids": np.array([enc.get("token_type_ids", [0] * len(enc["input_ids"]))], dtype=np.int64),
            },
        )
    ort_sec = time.time() - ort_only_t0

    assert max_logit_diff < 1e-3, f"PyTorch vs ONNX ロジット差が大きすぎます: {max_logit_diff}"
    match_rate = text_exact_matches / len(dev_rows)
    assert match_rate >= 0.99, f"出力テキスト一致率不足: {match_rate}"

    bench = {
        "source_model_dir": str(args.model_dir).replace("\\", "/"),
        "onnx_path": str(fp32_path).replace("\\", "/"),
        "onnx_bytes": int(fp32_path.stat().st_size),
        "onnx_md5": md5_file(fp32_path),
        "onnx_sha256": sha256_file(fp32_path),
        "opset": args.opset,
        "export_sec": round(t_export, 2),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "ort_inputs": in_names,
        "ort_outputs": out_names,
        "verify_rows": len(dev_rows),
        "verify_chars": total_chars,
        "max_abs_logit_diff_vs_pytorch": round(max_logit_diff, 8),
        "output_text_exact_match_rate": round(match_rate, 6),
        "cpu_ort_total_sec": round(ort_sec, 4),
        "cpu_ms_per_sentence": round((ort_sec * 1000.0) / len(dev_rows), 3),
        "cpu_chars_per_sec": round(total_chars / max(ort_sec, 1e-6), 1),
    }

    bench_path = Path(args.bench_out)
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    bench_path.write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(bench, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
