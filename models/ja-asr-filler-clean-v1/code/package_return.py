#!/usr/bin/env python3
"""第13号 ja-asr-filler-clean-v1: 成果物整理・Google Drive 返却配置・実ファイル MD5 確定スクリプト。

配置先: G:\\マイドライブ\\ミューズ共有用\\ASRフィラー第13号_20261127
保存済み評価 JSON とデータ統計 JSON から EVAL-REPORT.md を生成し、
全成果物を配置先にコピーした上で、配置先の実ファイルから直接サイズと MD5 を計測して
MANIFEST.json を作成・検証する。
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, List


DEFAULT_DEST = Path(r"G:\マイドライブ\ミューズ共有用\ASRフィラー第13号_20261127")


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def generate_eval_report(root: Path) -> Path:
    """保存済み JSON の実測値のみから EVAL-REPORT.md を生成する。"""
    build = json.loads((root / "data/pilot/build-stats.json").read_text(encoding="utf-8"))
    dev_cmp = json.loads((root / "eval/dev_comparison.json").read_text(encoding="utf-8"))
    onnx_b = json.loads((root / "eval/onnx_bench.json").read_text(encoding="utf-8"))
    sealed = json.loads((root / "eval/sealed_eval.json").read_text(encoding="utf-8"))
    hc = json.loads((root / "eval/handcrafted_asr_eval.json").read_text(encoding="utf-8"))
    hc_lock = json.loads((root / "data/eval/handcrafted-lock.json").read_text(encoding="utf-8"))

    tr = build["splits"]["train"]
    dv = build["splits"]["dev"]
    sl = build["splits"]["sealed"]

    lines: List[str] = [
        "# 第13号 `japan-opendata/ja-asr-filler-clean-v1` パイロット製作・封印評価レポート",
        "",
        f"- **作成日**: 2026-11-27",
        f"- **確定勝者ベースモデル**: `{dev_cmp['winner_name']}`（`O` ロジットバイアス: `{dev_cmp['winner_o_bias']}`）",
        f"- **総合判定（SPEC-v1 全4ゲート）**: **{'PASS（合格）' if sealed['all_gates_passed'] else 'FAIL（不合格）'}**",
        "",
        "---",
        "",
        "## 1. データ構築統計（`data/pilot/build-stats.json` 実測）",
        "",
        "| 分割 | 件数 | 正常文（ハードネガティブ） | 汚染文 | FILLER / REPEAT / REPAIR スパン数 | リーク検査 |",
        "|---|---:|---:|---:|---:|---|",
        f"| `train` | {tr['rows']:,} | {tr['clean_rows']:,} ({tr['hard_negative_clean_rows']:,}) | {tr['noisy_rows']:,} | {tr['span_counts']['FILLER']:,} / {tr['span_counts']['REPEAT']:,} / {tr['span_counts']['REPAIR']:,} | — |",
        f"| `dev` | {dv['rows']:,} | {dv['clean_rows']:,} ({dv['hard_negative_clean_rows']:,}) | {dv['noisy_rows']:,} | {dv['span_counts']['FILLER']:,} / {dv['span_counts']['REPEAT']:,} / {dv['span_counts']['REPAIR']:,} | group/doc/clean 重複 0 |",
        f"| `sealed-test` | {sl['rows']:,} | {sl['clean_rows']:,} ({sl['hard_negative_clean_rows']:,}) | {sl['noisy_rows']:,} | {sl['span_counts']['FILLER']:,} / {sl['span_counts']['REPEAT']:,} / {sl['span_counts']['REPAIR']:,} | group/doc/clean 重複 0 |",
        f"| 手作業ASR評価 | {hc_lock['rows']:,} | 30 (20) | 50 | — | 完全独立手作業文 |",
        "",
        "---",
        "",
        "## 2. `dev` 候補モデル比較・勝者選定（`eval/dev_comparison.json` 実測）",
        "",
        "| 候補モデル | 最適 `O` バイアス | 正常文誤除去/千字 | 汚染文意味語誤除去/千字 | フィラー再現率 | 言い直し正解率 | 繰り返し再現率 | dev 4ゲート |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cname, cinfo in dev_cmp["candidates"].items():
        b = cinfo["best_tuned"]
        lines.append(
            f"| `{cname}` | {b['o_bias']} | {b['clean_fp_per_1000']} | {b['noisy_keep_fp_per_1000']} | "
            f"{b['filler_exact_recall']:.4f} | {b['repair_exact_acc']:.4f} | {b['repeat_exact_recall']:.4f} | "
            f"{'PASS' if b['all_gates_passed_on_dev'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. ONNX FP32 変換・CPU 推論性能（`eval/onnx_bench.json` 実測）",
        "",
        f"- **ONNX サイズ**: `{onnx_b['onnx_bytes']:,}` bytes（MD5: `{onnx_b['onnx_md5']}`）",
        f"- **PyTorch との最大ロジット誤差**: `{onnx_b['max_abs_logit_diff_vs_pytorch']}`（出力テキスト完全一致率: `{onnx_b['output_text_exact_match_rate']}`）",
        f"- **CPU 推論速度**: `{onnx_b['cpu_chars_per_sec']}` 文字/秒（`{onnx_b['cpu_ms_per_sentence']}` ms/文）",
        "",
        "---",
        "",
        "## 4. 封印テスト評価結果（`eval/sealed_eval.json`・1回限り実測）",
        "",
        "| ゲート項目 | 実測値 | 合格ライン | 判定 |",
        "|---|---:|---|---|",
    ])
    for gname, g in sealed["gate_checks"].items():
        lines.append(f"| `{gname}` | `{g['value']}` | `{g['threshold']}` | **{'PASS' if g['passed'] else 'FAIL'}** |")

    lines.extend([
        "",
        f"- **封印テスト 繰り返し再現率（監視）**: `{sealed['repeat_exact_recall'] if 'repeat_exact_recall' in sealed else sealed['repeat_span_exact_recall']}`",
        f"- **封印テスト 正常文完全無傷率**: `{sealed['clean_intact_rate']}`（誤除去 `{sealed['clean_false_delete_chars']}` 文字 / `{sealed['clean_total_chars']}` 文字）",
        f"- **封印テスト クリーンテキスト完全一致率**: `{sealed['clean_text_exact_match_all']}`（文字 F1: `{sealed['char_level']['f1']}`）",
        "",
        "---",
        "",
        "## 5. 手作業「素のASR風テキスト」80文評価（`eval/handcrafted_asr_eval.json` 実測）",
        "",
        f"- **正常話し言葉（30文）誤除去率**: `{hc['clean_false_delete_chars_per_1000']}` 文字 / 1,000字（無傷率: `{hc['clean_intact_rate']}`）",
        f"- **汚染文意味語誤除去率（50文）**: `{hc['noisy_keep_false_delete_chars_per_1000']}` 文字 / 1,000字",
        f"- **フィラー再現率**: `{hc['filler_span_exact_recall']}` / **繰り返し再現率**: `{hc['repeat_span_exact_recall']}` / **言い直し正解率**: `{hc['repair_span_exact_accuracy']}`",
        f"- **全80文テキスト完全一致率**: `{hc['clean_text_exact_match_all']}`",
        "",
    ])

    report_path = root / "EVAL-REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    args = ap.parse_args()

    root = Path(args.root).resolve()
    dest = Path(args.dest)
    generate_eval_report(root)

    if dest.exists():
        # 再実行時の読み取り専用ファイルを含めクリーン化
        for p in dest.rglob("*"):
            if p.is_file():
                try:
                    p.chmod(0o666)
                except Exception:
                    pass
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    # 配置ファイルマッピング (src_rel -> dst_rel)
    copies: List[tuple] = [
        ("SPEC-v1.md", "SPEC-v1.md"),
        ("EVAL-REPORT.md", "EVAL-REPORT.md"),
        ("eval/sealed_eval.json", "eval/sealed_eval.json"),
        ("eval/handcrafted_asr_eval.json", "eval/handcrafted_asr_eval.json"),
        ("eval/dev_comparison.json", "eval/dev_comparison.json"),
        ("eval/onnx_bench.json", "eval/onnx_bench.json"),
        ("data/raw/sources_manifest.json", "data/sources_manifest.json"),
        ("data/pilot/build-stats.json", "data/build-stats.json"),
        ("data/pilot/injection_rules.json", "data/injection_rules.json"),
        ("data/pilot/sealed-lock.json", "data/sealed-lock.json"),
        ("data/pilot/train.jsonl", "data/train.jsonl"),
        ("data/pilot/dev.jsonl", "data/dev.jsonl"),
        ("data/pilot/sealed-test.jsonl", "data/sealed-test.jsonl"),
        ("data/eval/handcrafted_asr.jsonl", "data/handcrafted_asr.jsonl"),
        ("data/eval/handcrafted-lock.json", "data/handcrafted-lock.json"),
        ("onnx/model_fp32.onnx", "onnx/model_fp32.onnx"),
    ]
    for p in sorted((root / "runs/winner/final-baked").iterdir()):
        if p.is_file():
            copies.append((f"runs/winner/final-baked/{p.name}", f"model/{p.name}"))
    for p in sorted((root / "code").iterdir()):
        if p.is_file() and p.suffix == ".py":
            copies.append((f"code/{p.name}", f"code/{p.name}"))

    manifest_files: List[dict] = []
    for src_rel, dst_rel in copies:
        src_p = root / src_rel
        dst_p = dest / dst_rel
        assert src_p.exists(), f"コピー元が見つかりません: {src_p}"
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
        src_md5 = file_md5(src_p)
        dst_md5 = file_md5(dst_p)
        dst_size = dst_p.stat().st_size
        assert src_md5 == dst_md5, f"コピー後 MD5 不一致: {dst_rel}"
        assert dst_size > 0, f"0 バイトファイル検出: {dst_rel}"
        manifest_files.append(
            {
                "path": dst_rel,
                "size_bytes": int(dst_size),
                "md5": dst_md5,
            }
        )

    manifest = {
        "package_name": "ASRフィラー第13号_20261127",
        "model_id_planned": "japan-opendata/ja-asr-filler-clean-v1",
        "destination": str(dest),
        "total_files": len(manifest_files),
        "total_bytes": sum(x["size_bytes"] for x in manifest_files),
        "files": manifest_files,
    }
    dest_manifest = dest / "MANIFEST.json"
    dest_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(
        {"destination": str(dest), "total_files": len(manifest_files), "total_bytes": manifest["total_bytes"]},
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
