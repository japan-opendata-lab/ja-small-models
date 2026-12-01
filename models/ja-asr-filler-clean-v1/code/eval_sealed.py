#!/usr/bin/env python3
"""第13号 ja-asr-filler-clean-v1: 封印テスト評価 & 手作業「素のASR風テキスト」評価（1回限り）。

重要:
1. data/pilot/sealed-lock.json と data/pilot/sealed-test.jsonl の SHA-256 / MD5 一致を厳密検証する。
2. 確定済み ONNX モデル (onnx/model_fp32.onnx, CPUExecutionProvider) により、
   封印テスト 2,000 件と手作業「素のASR風テキスト」80 件を 1 回だけ評価する。
3. PyTorch (runs/winner/final-baked) との一致検証も行い、結果を JSON に保存する。
4. SPEC-v1.md §4 で固定した 4 ゲートに対して合否を判定し、結果をそのまま記録する。
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

_CWD = str(Path.cwd().resolve())
sys.path = [p for p in sys.path if p not in ("", ".") and str(Path(p).resolve()) != _CWD]

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_metrics as em  # noqa: E402
import offsets_util as ou  # noqa: E402


def verify_file_lock(data_path: Path, lock_path: Path) -> dict:
    """封印ロックファイルの MD5 / SHA-256 / サイズ・行数一致を検証する。"""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    raw = data_path.read_bytes()
    actual_md5 = hashlib.md5(raw).hexdigest()
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    assert actual_md5 == lock["md5"], f"MD5不一致 ({data_path}): {actual_md5} != {lock['md5']}"
    assert actual_sha256 == lock["sha256"], f"SHA256不一致 ({data_path}): {actual_sha256} != {lock['sha256']}"
    assert len(raw) == lock["bytes"], f"サイズ不一致 ({data_path}): {len(raw)} != {lock['bytes']}"
    return {
        "file": str(data_path).replace("\\", "/"),
        "bytes": len(raw),
        "md5": actual_md5,
        "sha256": actual_sha256,
        "lock_verified": True,
    }


def evaluate_dataset_with_onnx(
    rows: List[dict],
    tok,
    sess: ort.InferenceSession,
    pt_model=None,
    max_len: int = 256,
    max_examples_per_kind: int = 12,
) -> dict:
    """ONNX Runtime (CPUExecutionProvider) で推論し、全評価指標と PyTorch 一致率を返す。"""
    pred_masks: List[List[int]] = []
    pt_agree = 0
    total_chars = 0

    t0 = time.time()
    for row in rows:
        txt = row["input_text"]
        total_chars += len(txt)
        enc, offsets = ou.encode_with_offsets(tok, txt, max_len=max_len)
        ids_np = np.array([enc["input_ids"]], dtype=np.int64)
        mask_np = np.array([enc["attention_mask"]], dtype=np.int64)
        tti_np = np.array([enc.get("token_type_ids", [0] * len(enc["input_ids"]))], dtype=np.int64)

        ort_logits = sess.run(
            None,
            {"input_ids": ids_np, "attention_mask": mask_np, "token_type_ids": tti_np},
        )[0][0]
        pred_ids = ort_logits.argmax(axis=-1).tolist()
        ort_mask = ou.token_preds_to_char_mask(len(txt), offsets, pred_ids)
        pred_masks.append(ort_mask)

        if pt_model is not None:
            with torch.no_grad():
                kw = {
                    "input_ids": torch.from_numpy(ids_np),
                    "attention_mask": torch.from_numpy(mask_np),
                }
                if "token_type_ids" in tok.model_input_names:
                    kw["token_type_ids"] = torch.from_numpy(tti_np)
                pt_logits = pt_model(**kw).logits[0].numpy()
            pt_mask = ou.token_preds_to_char_mask(len(txt), offsets, pt_logits.argmax(axis=-1).tolist())
            if ou.apply_char_mask(txt, ort_mask) == ou.apply_char_mask(txt, pt_mask):
                pt_agree += 1

    elapsed = time.time() - t0
    metrics = em.evaluate_char_masks(rows, pred_masks, max_examples_per_kind=max_examples_per_kind)

    # 出典別・有無別・カテゴリ別サブ集計
    by_source: Dict[str, dict] = {}
    for src in sorted({r.get("source", "unknown") for r in rows}):
        sub_idx = [i for i, r in enumerate(rows) if r.get("source") == src]
        sub_rows = [rows[i] for i in sub_idx]
        sub_masks = [pred_masks[i] for i in sub_idx]
        sm = em.evaluate_char_masks(sub_rows, sub_masks, max_examples_per_kind=3)
        by_source[src] = {
            "rows": sm["rows"],
            "clean_fp_per_1000": sm["clean_false_delete_chars_per_1000"],
            "noisy_keep_fp_per_1000": sm["noisy_keep_false_delete_chars_per_1000"],
            "filler_exact_recall": sm["filler_span_exact_recall"],
            "repeat_exact_recall": sm["repeat_span_exact_recall"],
            "repair_exact_acc": sm["repair_span_exact_accuracy"],
            "char_f1": sm["char_level"]["f1"],
        }

    # 句読点なし (has_punct=False) vs あり (has_punct=True)
    by_punct: Dict[str, dict] = {}
    if any("has_punct" in r for r in rows):
        for flag in (False, True):
            sub_idx = [i for i, r in enumerate(rows) if r.get("has_punct") == flag]
            if not sub_idx:
                continue
            sm = em.evaluate_char_masks([rows[i] for i in sub_idx], [pred_masks[i] for i in sub_idx], max_examples_per_kind=2)
            key = "with_punct" if flag else "no_punct_asr"
            by_punct[key] = {
                "rows": sm["rows"],
                "clean_fp_per_1000": sm["clean_false_delete_chars_per_1000"],
                "noisy_keep_fp_per_1000": sm["noisy_keep_false_delete_chars_per_1000"],
                "filler_exact_recall": sm["filler_span_exact_recall"],
                "repeat_exact_recall": sm["repeat_span_exact_recall"],
                "repair_exact_acc": sm["repair_span_exact_accuracy"],
            }

    metrics["inference"] = {
        "backend": "onnxruntime_cpu_fp32",
        "elapsed_sec": round(elapsed, 3),
        "total_chars": total_chars,
        "chars_per_sec": round(total_chars / max(elapsed, 1e-6), 1),
        "ms_per_sentence": round((elapsed * 1000.0) / max(len(rows), 1), 3),
        "pytorch_output_match_rows": pt_agree if pt_model is not None else None,
        "pytorch_output_match_rate": round(pt_agree / len(rows), 6) if pt_model is not None else None,
    }
    metrics["by_source"] = by_source
    if by_punct:
        metrics["by_punct"] = by_punct
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="runs/winner/final-baked")
    ap.add_argument("--onnx", default="onnx/model_fp32.onnx")
    ap.add_argument("--sealed", default="data/pilot/sealed-test.jsonl")
    ap.add_argument("--sealed-lock", default="data/pilot/sealed-lock.json")
    ap.add_argument("--handcrafted", default="data/eval/handcrafted_asr.jsonl")
    ap.add_argument("--handcrafted-lock", default="data/eval/handcrafted-lock.json")
    ap.add_argument("--sealed-out", default="eval/sealed_eval.json")
    ap.add_argument("--handcrafted-out", default="eval/handcrafted_asr_eval.json")
    args = ap.parse_args()

    sealed_lock_ok = verify_file_lock(Path(args.sealed), Path(args.sealed_lock))
    hc_lock_ok = verify_file_lock(Path(args.handcrafted), Path(args.handcrafted_lock))

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(args.onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    pt_model = AutoModelForTokenClassification.from_pretrained(args.model_dir, dtype=torch.float32)
    pt_model.eval()

    sealed_rows = [json.loads(l) for l in open(args.sealed, encoding="utf-8")]
    hc_rows = [json.loads(l) for l in open(args.handcrafted, encoding="utf-8")]

    print("=== [1/2] 封印テスト (sealed-test.jsonl) を1回限り評価中 ===", flush=True)
    sealed_res = evaluate_dataset_with_onnx(
        sealed_rows, tok, sess, pt_model=pt_model, max_examples_per_kind=12
    )
    sealed_res["lock_verification"] = sealed_lock_ok
    sealed_res["onnx_model"] = str(args.onnx).replace("\\", "/")
    sealed_res["winner_model_dir"] = str(args.model_dir).replace("\\", "/")

    Path(args.sealed_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.sealed_out).write_text(json.dumps(sealed_res, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== [2/2] 手作業「素のASR風テキスト」(80文) を評価中 ===", flush=True)
    hc_res = evaluate_dataset_with_onnx(
        hc_rows, tok, sess, pt_model=pt_model, max_examples_per_kind=15
    )
    hc_res["lock_verification"] = hc_lock_ok
    # カテゴリ別（clean_normal, clean_hard など）詳細集計
    by_cat: Dict[str, dict] = {}
    for cat in ("clean_normal", "clean_hard", "filler", "repeat", "repair", "compound"):
        sub = [r for r in hc_rows if r.get("category") == cat]
        if not sub:
            continue
        # 既に推論済みのマスクを再構築せず個別取得
        sub_idx = [i for i, r in enumerate(hc_rows) if r.get("category") == cat]
        # evaluate_dataset_with_onnx 内で計算済みでないため高速再推論
        sub_m = evaluate_dataset_with_onnx(sub, tok, sess, pt_model=None, max_examples_per_kind=5)
        by_cat[cat] = {
            "rows": sub_m["rows"],
            "clean_fp_per_1000": sub_m["clean_false_delete_chars_per_1000"],
            "noisy_keep_fp_per_1000": sub_m["noisy_keep_false_delete_chars_per_1000"],
            "filler_exact_recall": sub_m["filler_span_exact_recall"],
            "repeat_exact_recall": sub_m["repeat_span_exact_recall"],
            "repair_exact_acc": sub_m["repair_span_exact_accuracy"],
            "exact_match_all": sub_m["clean_text_exact_match_all"],
        }
    hc_res["by_category"] = by_cat
    Path(args.handcrafted_out).write_text(json.dumps(hc_res, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 封印テスト ゲート判定サマリ ===", flush=True)
    print(json.dumps(sealed_res["gate_checks"], ensure_ascii=False, indent=2), flush=True)
    print("all_gates_passed:", sealed_res["all_gates_passed"], flush=True)
    print("\n=== 手作業80文 サマリ ===", flush=True)
    print(json.dumps(
        {
            "clean_fp_per_1000": hc_res["clean_false_delete_chars_per_1000"],
            "clean_intact_rate": hc_res["clean_intact_rate"],
            "noisy_keep_fp_per_1000": hc_res["noisy_keep_false_delete_chars_per_1000"],
            "filler_exact_recall": hc_res["filler_span_exact_recall"],
            "repeat_exact_recall": hc_res["repeat_span_exact_recall"],
            "repair_exact_acc": hc_res["repair_span_exact_accuracy"],
            "exact_match_all": hc_res["clean_text_exact_match_all"],
        },
        ensure_ascii=False,
        indent=2,
    ), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
