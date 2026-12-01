#!/usr/bin/env python3
"""第13号 ja-asr-filler-clean-v1 共通評価指標・失敗例抽出モジュール。

SPEC-v1.md §4 で学習前に固定した4ゲートと監視指標を一貫して算出する。
物差しおよび合格ラインは本モジュール内で固定し、学習後に変更しない。
"""
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offsets_util as ou  # noqa: E402

# SPEC-v1.md §4 固定ゲート（変更不可）
GATES = {
    "clean_false_delete_chars_per_1000_max": 1.0,
    "noisy_keep_false_delete_chars_per_1000_max": 2.0,
    "filler_span_exact_recall_min": 0.85,
    "repair_span_exact_accuracy_min": 0.75,
}


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    f05 = (1.25 * p * r) / (0.25 * p + r) if (0.25 * p + r) > 0 else 0.0
    return {
        "precision": round(p, 6),
        "recall": round(r, 6),
        "f1": round(f1, 6),
        "f05": round(f05, 6),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def evaluate_char_masks(
    rows: List[dict],
    pred_masks: List[List[int]],
    max_examples_per_kind: int = 10,
) -> dict:
    """参照行リストと予測文字削除マスク列から全指標と失敗例を算出する。"""
    assert len(rows) == len(pred_masks), f"件数不一致: {len(rows)} != {len(pred_masks)}"

    clean_total_chars = 0
    clean_fp_chars = 0
    clean_fp_spans = 0
    clean_rows_count = 0
    clean_intact_rows = 0

    noisy_rows_count = 0
    noisy_keep_chars = 0
    noisy_keep_fp_chars = 0

    # 文字レベル TP/FP/FN（全件合計）
    ch_tp = ch_fp = ch_fn = 0
    exact_text_matches = 0

    # 種別別スパン境界完全一致（予測削除マスクがゴールドスパン [start, end) の内側をすべて1、直前・直後を0にするか）
    span_stats: Dict[str, Dict[str, int]] = {
        "FILLER": {"total": 0, "exact_hit": 0, "partial_hit": 0},
        "REPEAT": {"total": 0, "exact_hit": 0, "partial_hit": 0},
        "REPAIR": {"total": 0, "exact_hit": 0, "partial_hit": 0, "boundary_clean_hit": 0},
    }
    repair_rows_total = 0
    repair_rows_exact_text = 0

    failures_false_delete_clean: List[dict] = []
    failures_false_delete_noisy: List[dict] = []
    failures_missed: List[dict] = []
    failures_repair: List[dict] = []

    for row, pred_mask in zip(rows, pred_masks):
        text = row["input_text"]
        n = len(text)
        assert len(pred_mask) == n, f"文字数不一致 id={row.get('id')}: {len(pred_mask)} != {n}"

        gold_spans = row.get("spans", [])
        gold_mask = [0] * n
        for sp in gold_spans:
            for ci in range(int(sp["start"]), int(sp["end"])):
                gold_mask[ci] = 1

        pred_clean = ou.apply_char_mask(text, pred_mask)
        is_exact_text = pred_clean == row["clean_text"]
        if is_exact_text:
            exact_text_matches += 1

        fp_here = sum(1 for g, p in zip(gold_mask, pred_mask) if g == 0 and p == 1)
        fn_here = sum(1 for g, p in zip(gold_mask, pred_mask) if g == 1 and p == 0)
        tp_here = sum(1 for g, p in zip(gold_mask, pred_mask) if g == 1 and p == 1)
        ch_tp += tp_here
        ch_fp += fp_here
        ch_fn += fn_here

        pred_spans = ou.mask_to_spans(pred_mask)

        if not gold_spans:
            clean_rows_count += 1
            clean_total_chars += n
            clean_fp_chars += fp_here
            clean_fp_spans += len(pred_spans)
            if fp_here == 0:
                clean_intact_rows += 1
            elif len(failures_false_delete_clean) < max_examples_per_kind:
                deleted_frags = [text[a:b] for a, b in pred_spans]
                failures_false_delete_clean.append(
                    {
                        "id": row.get("id"),
                        "failure_type": "false_delete_clean",
                        "source": row.get("source"),
                        "is_hard_negative": row.get("is_hard_negative", False),
                        "input_text": text,
                        "expected_clean": row["clean_text"],
                        "predicted_clean": pred_clean,
                        "wrongly_deleted": deleted_frags,
                    }
                )
        else:
            noisy_rows_count += 1
            keep_len = n - sum(gold_mask)
            noisy_keep_chars += keep_len
            noisy_keep_fp_chars += fp_here
            if fp_here > 0 and len(failures_false_delete_noisy) < max_examples_per_kind:
                wrong_del_spans = ou.mask_to_spans(
                    [1 if (g == 0 and p == 1) else 0 for g, p in zip(gold_mask, pred_mask)]
                )
                failures_false_delete_noisy.append(
                    {
                        "id": row.get("id"),
                        "failure_type": "false_delete_meaningful",
                        "phenomenon": row.get("phenomenon"),
                        "input_text": text,
                        "expected_clean": row["clean_text"],
                        "predicted_clean": pred_clean,
                        "wrongly_deleted": [text[a:b] for a, b in wrong_del_spans],
                    }
                )

            has_repair = any(sp["type"] == "REPAIR" for sp in gold_spans)
            if has_repair:
                repair_rows_total += 1
                if is_exact_text:
                    repair_rows_exact_text += 1

            # スパンごとの完全一致・部分一致判定
            for sp in gold_spans:
                st, ed, stype = int(sp["start"]), int(sp["end"]), str(sp["type"])
                span_stats[stype]["total"] += 1
                inside_all = all(pred_mask[ci] == 1 for ci in range(st, ed))
                left_clean = (st == 0) or (gold_mask[st - 1] == 1) or (pred_mask[st - 1] == 0)
                right_clean = (ed == n) or (gold_mask[ed] == 1) or (pred_mask[ed] == 0)
                inside_any = any(pred_mask[ci] == 1 for ci in range(st, ed))

                exact_ok = inside_all and left_clean and right_clean
                if exact_ok:
                    span_stats[stype]["exact_hit"] += 1
                if inside_any:
                    span_stats[stype]["partial_hit"] += 1
                if stype == "REPAIR":
                    # 直後の訂正後語句先頭(ed)を傷つけずにリペア対象を完全除去できたか
                    if inside_all and right_clean and left_clean:
                        span_stats["REPAIR"]["boundary_clean_hit"] += 1
                    elif len(failures_repair) < max_examples_per_kind:
                        failures_repair.append(
                            {
                                "id": row.get("id"),
                                "failure_type": "repair_error",
                                "input_text": text,
                                "expected_clean": row["clean_text"],
                                "predicted_clean": pred_clean,
                                "gold_repair_span": text[st:ed],
                            }
                        )
                elif not exact_ok and len(failures_missed) < max_examples_per_kind:
                    failures_missed.append(
                        {
                            "id": row.get("id"),
                            "failure_type": "missed_or_partial_disfluency",
                            "span_type": stype,
                            "input_text": text,
                            "expected_clean": row["clean_text"],
                            "predicted_clean": pred_clean,
                            "gold_span": text[st:ed],
                        }
                    )

    clean_fp_per_1000 = (clean_fp_chars * 1000.0 / clean_total_chars) if clean_total_chars > 0 else 0.0
    clean_fp_spans_per_1000 = (clean_fp_spans * 1000.0 / clean_total_chars) if clean_total_chars > 0 else 0.0
    clean_intact_rate = (clean_intact_rows / clean_rows_count) if clean_rows_count > 0 else 0.0
    noisy_keep_fp_per_1000 = (noisy_keep_fp_chars * 1000.0 / noisy_keep_chars) if noisy_keep_chars > 0 else 0.0

    def _ratio(num: int, den: int) -> float:
        return round(num / den, 6) if den > 0 else 0.0

    filler_recall = _ratio(span_stats["FILLER"]["exact_hit"], span_stats["FILLER"]["total"])
    repeat_recall = _ratio(span_stats["REPEAT"]["exact_hit"], span_stats["REPEAT"]["total"])
    repair_acc = _ratio(span_stats["REPAIR"]["boundary_clean_hit"], span_stats["REPAIR"]["total"])

    gate_checks = {
        "clean_false_delete_chars_per_1000": {
            "value": round(clean_fp_per_1000, 4),
            "threshold": f"<= {GATES['clean_false_delete_chars_per_1000_max']}",
            "passed": clean_fp_per_1000 <= GATES["clean_false_delete_chars_per_1000_max"],
        },
        "noisy_keep_false_delete_chars_per_1000": {
            "value": round(noisy_keep_fp_per_1000, 4),
            "threshold": f"<= {GATES['noisy_keep_false_delete_chars_per_1000_max']}",
            "passed": noisy_keep_fp_per_1000 <= GATES["noisy_keep_false_delete_chars_per_1000_max"],
        },
        "filler_span_exact_recall": {
            "value": filler_recall,
            "threshold": f">= {GATES['filler_span_exact_recall_min']}",
            "passed": filler_recall >= GATES["filler_span_exact_recall_min"],
        },
        "repair_span_exact_accuracy": {
            "value": repair_acc,
            "threshold": f">= {GATES['repair_span_exact_accuracy_min']}",
            "passed": repair_acc >= GATES["repair_span_exact_accuracy_min"],
        },
    }
    all_passed = all(g["passed"] for g in gate_checks.values())

    return {
        "rows": len(rows),
        "clean_rows": clean_rows_count,
        "noisy_rows": noisy_rows_count,
        "clean_total_chars": clean_total_chars,
        "clean_false_delete_chars": clean_fp_chars,
        "clean_false_delete_spans": clean_fp_spans,
        "clean_false_delete_chars_per_1000": round(clean_fp_per_1000, 4),
        "clean_false_delete_spans_per_1000": round(clean_fp_spans_per_1000, 4),
        "clean_intact_rate": round(clean_intact_rate, 6),
        "noisy_keep_chars": noisy_keep_chars,
        "noisy_keep_false_delete_chars": noisy_keep_fp_chars,
        "noisy_keep_false_delete_chars_per_1000": round(noisy_keep_fp_per_1000, 4),
        "filler_span_exact_recall": filler_recall,
        "filler_span_partial_recall": _ratio(span_stats["FILLER"]["partial_hit"], span_stats["FILLER"]["total"]),
        "repeat_span_exact_recall": repeat_recall,
        "repeat_span_partial_recall": _ratio(span_stats["REPEAT"]["partial_hit"], span_stats["REPEAT"]["total"]),
        "repair_span_exact_accuracy": repair_acc,
        "repair_span_partial_recall": _ratio(span_stats["REPAIR"]["partial_hit"], span_stats["REPAIR"]["total"]),
        "repair_sentence_exact_match": _ratio(repair_rows_exact_text, repair_rows_total),
        "clean_text_exact_match_all": _ratio(exact_text_matches, len(rows)),
        "char_level": _prf(ch_tp, ch_fp, ch_fn),
        "span_counts": span_stats,
        "gate_checks": gate_checks,
        "all_gates_passed": all_passed,
        "failure_examples": {
            "false_delete_clean": failures_false_delete_clean,
            "false_delete_meaningful": failures_false_delete_noisy,
            "missed_or_partial": failures_missed,
            "repair_error": failures_repair,
        },
    }
