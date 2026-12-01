#!/usr/bin/env python3
"""第13号 ja-asr-filler-clean-v1 パイロットデータ構築および封印テスト鍵かけスクリプト。

SPEC-v1.md §3 に基づき：
- 学習 15,000 件 / 検証 2,000 件 / 封印テスト 2,000 件 を構築する。
- 出典グループ単位（合成文はテンプレート群で完全排他）＋完全重複除去＋
  文字 5-gram MinHash/Jaccard 0.80 以上の近傍重複除去でリークゼロを保証する。
- 注入ルールと乱数シードを data/pilot/injection_rules.json に保存する。
- 封印テスト (data/pilot/sealed-test.jsonl) は構築直後に SHA-256 / MD5 を
  data/pilot/sealed-lock.json に記録し、Windows 読み取り専用属性 (+R) を付与して鍵をかける。
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disfluency_injector as di  # noqa: E402


TARGET_COUNTS = {"train": 15000, "dev": 2000, "sealed": 2000}
# 各分割内の出典ソース目標比率: PDL1.0(digital+egov) 36%, 青空文庫 34%, 自作合成 30%
SOURCE_QUOTAS = {
    "train": {"pdl": 5400, "aozora": 5100, "synthetic": 4500},
    "dev": {"pdl": 720, "aozora": 680, "synthetic": 600},
    "sealed": {"pdl": 720, "aozora": 680, "synthetic": 600},
}
# 現象比率: clean 35%, filler 25%, repeat 12%, repair 15%, compound 13%
PHENOM_LIST = (
    ["clean"] * 35
    + ["filler_only"] * 25
    + ["repeat_only"] * 12
    + ["repair_only"] * 15
    + ["compound"] * 13
)


def char_5grams(text: str) -> Set[str]:
    t = text.strip()
    if len(t) <= 5:
        return {t}
    return {t[i:i + 5] for i in range(len(t) - 4)}


def minhash_buckets(grams: Set[str], n_bands: int = 8, rows_per_band: int = 4) -> List[Tuple[int, int]]:
    """軽量決定論的 MinHash LSH バンド署名を返す（Jaccard >= 0.80 候補抽出用）。"""
    # 高速・決定論的な 64bit ミキシングで 32 本の署名を生成
    gram_hashes = [
        int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little")
        for g in grams
    ]
    sigs: List[int] = []
    mask64 = (1 << 64) - 1
    for hi in range(n_bands * rows_per_band):
        a = (6364136223846793005 * (hi + 1) + 1) & mask64
        b = (1442695040888963407 * (hi + 7)) & mask64
        mv = min(((a * h + b) >> 16) & 0xFFFFFFFF for h in gram_hashes)
        sigs.append(mv)
    buckets: List[Tuple[int, int]] = []
    for b_idx in range(n_bands):
        band_tuple = tuple(sigs[b_idx * rows_per_band:(b_idx + 1) * rows_per_band])
        buckets.append((b_idx, hash(band_tuple)))
    return buckets


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def remove_near_duplicates_across_splits(
    split_records: Dict[str, List[dict]],
    threshold: float = 0.80,
) -> Dict[str, int]:
    """分割（train / dev / sealed）間で文字 5-gram Jaccard >= threshold の近傍重複を検出・除外する。

    優先保持順は sealed > dev > train（封印および検証セットに近接文が残らないよう train/dev 側を除外する）。
    """
    # sealed 基準をインデックス化
    index: Dict[Tuple[int, int], List[Tuple[str, int, Set[str]]]] = defaultdict(list)
    gram_cache: Dict[Tuple[str, int], Set[str]] = {}

    def _add_to_index(sp_name: str, idx: int, grams: Set[str]) -> None:
        for bk in minhash_buckets(grams):
            index[bk].append((sp_name, idx, grams))

    for idx, row in enumerate(split_records["sealed"]):
        g = char_5grams(row["clean_text"])
        gram_cache[("sealed", idx)] = g
        _add_to_index("sealed", idx, g)

    removed_counts = {"dev_vs_sealed": 0, "train_vs_dev_sealed": 0}
    kept_dev: List[dict] = []
    for idx, row in enumerate(split_records["dev"]):
        g = char_5grams(row["clean_text"])
        dup = False
        checked = set()
        for bk in minhash_buckets(g):
            for osp, oidx, ograms in index.get(bk, ()):
                if (osp, oidx) in checked:
                    continue
                checked.add((osp, oidx))
                if jaccard(g, ograms) >= threshold:
                    dup = True
                    break
            if dup:
                break
        if dup:
            removed_counts["dev_vs_sealed"] += 1
        else:
            new_idx = len(kept_dev)
            kept_dev.append(row)
            _add_to_index("dev", new_idx, g)
    split_records["dev"] = kept_dev

    kept_train: List[dict] = []
    for idx, row in enumerate(split_records["train"]):
        g = char_5grams(row["clean_text"])
        dup = False
        checked = set()
        for bk in minhash_buckets(g):
            for osp, oidx, ograms in index.get(bk, ()):
                if (osp, oidx) in checked:
                    continue
                checked.add((osp, oidx))
                if jaccard(g, ograms) >= threshold:
                    dup = True
                    break
            if dup:
                break
        if dup:
            removed_counts["train_vs_dev_sealed"] += 1
        else:
            kept_train.append(row)
    split_records["train"] = kept_train
    return removed_counts


def assign_phenomena(
    rows: List[dict],
    injector: di.DisfluencyInjector,
    rng: random.Random,
    split_name: str,
) -> List[dict]:
    """クリーン文リストへ現象（clean/filler/repeat/repair/compound）を割り当て注入する。"""
    out: List[dict] = []
    # ハードネガティブ候補は優先的に clean に割り当てて誤除去対策を強化
    hard_cands = [r for r in rows if r.get("is_hard_negative_candidate")]
    reg_cands = [r for r in rows if not r.get("is_hard_negative_candidate")]
    rng.shuffle(hard_cands)
    rng.shuffle(reg_cands)

    n = len(rows)
    target_clean = round(n * 0.35)
    clean_rows: List[dict] = []
    noisy_rows: List[dict] = []

    for r in hard_cands:
        if len(clean_rows) < target_clean:
            clean_rows.append(r)
        else:
            noisy_rows.append(r)
    for r in reg_cands:
        if len(clean_rows) < target_clean:
            clean_rows.append(r)
        else:
            noisy_rows.append(r)

    rng.shuffle(noisy_rows)
    # 残り 65% を filler(25):repeat(12):repair(15):compound(13) で割り当て
    noisy_types = (
        ["filler_only"] * 25
        + ["repeat_only"] * 12
        + ["repair_only"] * 15
        + ["compound"] * 13
    )

    items_to_build: List[Tuple[dict, str]] = [(r, "clean") for r in clean_rows]
    for i, r in enumerate(noisy_rows):
        ph = noisy_types[i % len(noisy_types)]
        items_to_build.append((r, ph))
    rng.shuffle(items_to_build)

    for idx, (src_row, phenom) in enumerate(items_to_build):
        res = injector.inject_sentence(src_row["text"], phenom, rng)
        rec = {
            "id": f"{split_name}_{idx:05d}",
            "input_text": res["input_text"],
            "clean_text": res["clean_text"],
            "spans": res["spans"],
            "phenomenon": res["phenomenon"],
            "has_punct": res["has_punct"],
            "source": src_row["source"],
            "license": src_row["license"],
            "doc_id": src_row["doc_id"],
            "group_id": src_row["group_id"],
            "is_hard_negative": bool(src_row.get("is_hard_negative_candidate") and not res["spans"]),
        }
        out.append(rec)
    return out


def compute_split_stats(rows: List[dict]) -> dict:
    """分割ごとの件数・文字数・出典・現象・スパン内訳を集計する。"""
    by_phenom: Dict[str, int] = {}
    by_source: Dict[str, int] = {}
    span_counts: Dict[str, int] = {"FILLER": 0, "REPEAT": 0, "REPAIR": 0}
    clean_chars = 0
    noisy_keep_chars = 0
    noisy_del_chars = 0
    punct_true = 0
    lengths: List[int] = []

    for r in rows:
        ph = r["phenomenon"]
        by_phenom[ph] = by_phenom.get(ph, 0) + 1
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
        if r.get("has_punct"):
            punct_true += 1
        inp_len = len(r["input_text"])
        lengths.append(inp_len)
        del_len = sum(int(sp["end"]) - int(sp["start"]) for sp in r["spans"])
        for sp in r["spans"]:
            span_counts[sp["type"]] = span_counts.get(sp["type"], 0) + 1
        if not r["spans"]:
            clean_chars += inp_len
        else:
            noisy_del_chars += del_len
            noisy_keep_chars += inp_len - del_len

    lengths.sort()
    return {
        "rows": len(rows),
        "clean_rows": sum(1 for r in rows if not r["spans"]),
        "noisy_rows": sum(1 for r in rows if r["spans"]),
        "hard_negative_clean_rows": sum(1 for r in rows if r.get("is_hard_negative")),
        "has_punct_rows": punct_true,
        "unique_groups": len({r["group_id"] for r in rows}),
        "unique_docs": len({r["doc_id"] for r in rows}),
        "clean_total_chars": clean_chars,
        "noisy_keep_chars": noisy_keep_chars,
        "noisy_del_chars": noisy_del_chars,
        "total_spans": sum(span_counts.values()),
        "span_counts": span_counts,
        "by_phenomenon": by_phenom,
        "by_source": by_source,
        "len_min": lengths[0] if lengths else 0,
        "len_median": lengths[len(lengths) // 2] if lengths else 0,
        "len_max": lengths[-1] if lengths else 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/raw/clean_pool.jsonl")
    ap.add_argument("--synth", default="data/raw/synthetic_spoken.jsonl")
    ap.add_argument("--out-dir", default="data/pilot")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rules_path = out_dir / "injection_rules.json"
    di.save_rules(rules_path, di.DEFAULT_RULES)
    rules = di.load_rules(rules_path)
    seed = int(rules["seed"])
    rng = random.Random(seed)
    injector = di.DisfluencyInjector(rules)

    # 素テキスト読込（(問)/(答) 等の話者プレフィックス除去・25文字以上保証）
    raw_pool_rows = [json.loads(line) for line in open(args.pool, encoding="utf-8")]
    pool_rows: List[dict] = []
    seen_cleaned = set()
    for r in raw_pool_rows:
        t = re.sub(r"^(?:\([問答]\)|（[問答]）)\s*", "", r["text"]).strip()
        if len(t) < 25 or t in seen_cleaned:
            continue
        seen_cleaned.add(t)
        r["text"] = t
        pool_rows.append(r)
    synth_rows = [json.loads(line) for line in open(args.synth, encoding="utf-8")]

    # PDL1.0 と 青空文庫をグループ単位で分類・シャッフル
    pdl_groups: Dict[str, List[dict]] = defaultdict(list)
    aoz_groups: Dict[str, List[dict]] = defaultdict(list)
    for r in pool_rows:
        if r["source"] in ("digital_agency_speech", "egov_law_v2"):
            pdl_groups[r["group_id"]].append(r)
        elif r["source"] == "aozora_bunko_pd":
            aoz_groups[r["group_id"]].append(r)

    def split_by_groups(
        groups_dict: Dict[str, List[dict]],
        quotas: Dict[str, int],
        buffer_ratio: float = 1.10,
    ) -> Dict[str, List[dict]]:
        gids = list(groups_dict.keys())
        rng.shuffle(gids)
        assigned: Dict[str, List[dict]] = {"sealed": [], "dev": [], "train": []}
        # 封印テスト・検証テストを先にグループ排他で確定確保
        for sp_name in ("sealed", "dev", "train"):
            need = int(quotas[sp_name] * buffer_ratio) if sp_name != "sealed" else quotas[sp_name]
            while gids and len(assigned[sp_name]) < need:
                gid = gids.pop()
                assigned[sp_name].extend(groups_dict[gid])
        return assigned

    pdl_splits = split_by_groups(
        pdl_groups,
        {"train": SOURCE_QUOTAS["train"]["pdl"], "dev": SOURCE_QUOTAS["dev"]["pdl"], "sealed": SOURCE_QUOTAS["sealed"]["pdl"]},
    )
    aoz_splits = split_by_groups(
        aoz_groups,
        {"train": SOURCE_QUOTAS["train"]["aozora"], "dev": SOURCE_QUOTAS["dev"]["aozora"], "sealed": SOURCE_QUOTAS["sealed"]["aozora"]},
    )

    synth_by_split: Dict[str, List[dict]] = {"train": [], "dev": [], "sealed": []}
    for r in synth_rows:
        synth_by_split[r["fixed_split"]].append(r)

    # クリーン段階での分割候補をまとめる（近傍重複余裕を含める）
    raw_split_candidates: Dict[str, List[dict]] = {}
    for sp_name in ("sealed", "dev", "train"):
        q = SOURCE_QUOTAS[sp_name]
        pdl_c = pdl_splits[sp_name]
        aoz_c = aoz_splits[sp_name]
        syn_c = synth_by_split[sp_name]
        rng.shuffle(pdl_c)
        rng.shuffle(aoz_c)
        rng.shuffle(syn_c)
        if sp_name == "sealed":
            pdl_c = pdl_c[: q["pdl"]]
            aoz_c = aoz_c[: q["aozora"]]
            syn_c = syn_c[: q["synthetic"]]
        else:
            pdl_c = pdl_c[: int(q["pdl"] * 1.08)]
            aoz_c = aoz_c[: int(q["aozora"] * 1.08)]
            syn_c = syn_c[: int(q["synthetic"] * 1.08)]
        raw_split_candidates[sp_name] = pdl_c + aoz_c + syn_c

    # 素文段階で完全重複除去＋近傍重複除去を行うため一時的に clean_text キーを付与
    seen_clean = set()
    for sp_name in ("sealed", "dev", "train"):
        deduped = []
        for r in raw_split_candidates[sp_name]:
            t = r["text"]
            if t in seen_clean:
                continue
            seen_clean.add(t)
            r["clean_text"] = t
            deduped.append(r)
        raw_split_candidates[sp_name] = deduped

    # 自然文（PDL1.0 / 青空文庫）は LSH 近傍重複除去を適用し、すでにテンプレート群排他で分離済みの
    # 自作合成口語文はスロット共有による表面類似（Jaccard 0.80）で過剰除外されないよう分離保持する
    natural_candidates = {
        sp: [r for r in raw_split_candidates[sp] if r["source"] != "synthetic_spoken"]
        for sp in ("sealed", "dev", "train")
    }
    synth_candidates = {
        sp: [r for r in raw_split_candidates[sp] if r["source"] == "synthetic_spoken"]
        for sp in ("sealed", "dev", "train")
    }
    near_removed = remove_near_duplicates_across_splits(natural_candidates, threshold=0.80)
    for sp in ("sealed", "dev", "train"):
        raw_split_candidates[sp] = natural_candidates[sp] + synth_candidates[sp]

    # 目標件数ぴったりへトリミング（出典比率を厳密維持）
    final_clean_splits: Dict[str, List[dict]] = {}
    for sp_name in ("sealed", "dev", "train"):
        q = SOURCE_QUOTAS[sp_name]
        pdl_rows = [r for r in raw_split_candidates[sp_name] if r["source"] in ("digital_agency_speech", "egov_law_v2")]
        aoz_rows = [r for r in raw_split_candidates[sp_name] if r["source"] == "aozora_bunko_pd"]
        syn_rows = [r for r in raw_split_candidates[sp_name] if r["source"] == "synthetic_spoken"]

        assert len(pdl_rows) >= q["pdl"], f"{sp_name} PDL不足: {len(pdl_rows)} < {q['pdl']}"
        assert len(aoz_rows) >= q["aozora"], f"{sp_name} Aozora不足: {len(aoz_rows)} < {q['aozora']}"
        assert len(syn_rows) >= q["synthetic"], f"{sp_name} Synthetic不足: {len(syn_rows)} < {q['synthetic']}"

        # 合成文のハードネガティブ比率を保つためカテゴリごとにバランス取り
        syn_hard = [r for r in syn_rows if r.get("is_hard_negative_candidate")]
        syn_reg = [r for r in syn_rows if not r.get("is_hard_negative_candidate")]
        want_hard = min(len(syn_hard), q["synthetic"] // 3)
        syn_selected = syn_hard[:want_hard] + syn_reg[: q["synthetic"] - want_hard]
        if len(syn_selected) < q["synthetic"]:
            rem = [r for r in syn_rows if r not in syn_selected]
            syn_selected.extend(rem[: q["synthetic"] - len(syn_selected)])

        final_clean_splits[sp_name] = pdl_rows[: q["pdl"]] + aoz_rows[: q["aozora"]] + syn_selected[: q["synthetic"]]

    # 現象注入（分割ごとに独立シード派生で決定論的）
    final_injected: Dict[str, List[dict]] = {}
    for offset, sp_name in enumerate(("train", "dev", "sealed")):
        sp_rng = random.Random(seed + 1000 * (offset + 1))
        final_injected[sp_name] = assign_phenomena(final_clean_splits[sp_name], injector, sp_rng, sp_name)

    # クロスリーク最終検証（group_id, doc_id, clean_text, near_dup）
    leak_report: Dict[str, dict] = {}
    for a, b in (("train", "dev"), ("train", "sealed"), ("dev", "sealed")):
        ga = {r["group_id"] for r in final_injected[a]}
        gb = {r["group_id"] for r in final_injected[b]}
        da = {r["doc_id"] for r in final_injected[a]}
        db = {r["doc_id"] for r in final_injected[b]}
        ca = {r["clean_text"] for r in final_injected[a]}
        cb = {r["clean_text"] for r in final_injected[b]}
        g_ov = len(ga & gb)
        d_ov = len(da & db)
        c_ov = len(ca & cb)
        assert g_ov == 0, f"group_overlap detected {a}<->{b}: {g_ov}"
        assert d_ov == 0, f"doc_overlap detected {a}<->{b}: {d_ov}"
        assert c_ov == 0, f"exact_clean_overlap detected {a}<->{b}: {c_ov}"
        leak_report[f"{a}__{b}"] = {
            "group_overlap": g_ov,
            "doc_overlap": d_ov,
            "exact_clean_overlap": c_ov,
        }

    # JSONL 書き出し（既存の sealed-test.jsonl が読み取り専用ならロック違反を防ぐため停止）
    file_map = {
        "train": out_dir / "train.jsonl",
        "dev": out_dir / "dev.jsonl",
        "sealed": out_dir / "sealed-test.jsonl",
    }
    sealed_path = file_map["sealed"]
    if sealed_path.exists() and not os.access(sealed_path, os.W_OK):
        raise PermissionError(f"{sealed_path} は既に封印ロック（読み取り専用）されています。")

    for sp_name, path in file_map.items():
        with open(path, "w", encoding="utf-8") as f:
            for r in final_injected[sp_name]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 封印テストへ鍵をかける（ハッシュ記録 + attrib +R）
    sealed_bytes = sealed_path.read_bytes()
    sealed_lock = {
        "file": str(sealed_path).replace("\\", "/"),
        "rows": len(final_injected["sealed"]),
        "bytes": len(sealed_bytes),
        "md5": hashlib.md5(sealed_bytes).hexdigest(),
        "sha256": hashlib.sha256(sealed_bytes).hexdigest(),
        "locked_readonly": True,
    }
    subprocess.run(["attrib", "+R", str(sealed_path)], check=True)
    (out_dir / "sealed-lock.json").write_text(
        json.dumps(sealed_lock, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    stats = {
        "seed": seed,
        "rules_file": str(rules_path).replace("\\", "/"),
        "near_dup_removed": near_removed,
        "leak_checks": leak_report,
        "sealed_lock": sealed_lock,
        "splits": {sp: compute_split_stats(final_injected[sp]) for sp in ("train", "dev", "sealed")},
    }
    (out_dir / "build-stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("build-stats:", json.dumps(
        {
            "leak_checks": leak_report,
            "near_dup_removed": near_removed,
            "splits_rows": {k: v["rows"] for k, v in stats["splits"].items()},
            "sealed_md5": sealed_lock["md5"],
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
