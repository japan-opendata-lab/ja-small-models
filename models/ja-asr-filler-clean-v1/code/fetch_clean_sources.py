#!/usr/bin/env python3
"""商用クリーンな日本語素テキストを収集し data/raw/clean_pool.jsonl を構築する。

対象ソース（研究限定コーパス・FineWeb-2 は不使用）:
1. デジタル庁ウェブサイト 大臣等記者会見 (/speech/*, PDL1.0)
2. デジタル庁 e-Gov 法令 API v2 (現代口語体法律, PDL1.0 / 著作権法第13条)
3. 青空文庫ローカルアーカイブ (作品・人物とも著作権なし、新字新仮名のみ)

出力:
- data/raw/clean_pool.jsonl
- data/raw/sources_manifest.json
"""
import argparse
import gzip
import html
import json
import random
import re
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_AOZORA_PATH = Path("data/raw/aozorabunko-dedupe-clean.jsonl.gz")

# 素テキスト側に既にあると正解と紛らわしい表現を除外するフィルタ
FILLER_CONTAM_RE = re.compile(
    r"(?:^|[、。\s「『（(])(?:えー+と?|えっと|ええと|あのー+|えー|あー+|うーん|まー+|まあその|そのー+|なんていうか|なんかその)"
)
OLD_KANA_RE = re.compile(r"[ゐゑヰヱ]|(?:でふ|てふ|さう|かう|やう|けふ|おもふ|いふ)")
JAPANESE_CHAR_RE = re.compile(r"[ぁ-んァ-ヶ一-龥々]")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？])\s*")
SPEECH_META_RE = re.compile(
    r"^(?:日時|場所|出席|発言者|大臣等会見|最終更新日|公開日|（令和|（平成|\(令和|\(平成|※|【|＜|<|記：|問：|答：|大臣：|記者：)"
)
PAREN_SPEAKER_RE = re.compile(r"^(?:大臣|記者|司会|事務方|質問|回答|（.*?）|【.*?】)\s*[：:]?\s*")
URL_OR_ASCII_NOISE_RE = re.compile(r"https?://|www\.|\.pdf|\.xlsx|\.docx|Copyright|All Rights Reserved", re.I)


def http_get_text(url: str, timeout: int = 12) -> str:
    """User-Agent 付きで UTF-8 テキストを取得する。"""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "JapanOpenDataLab-PilotBuilder/1.0 (+https://www.digital.go.jp)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


def normalize_surface(text: str) -> str:
    """制御文字・過剰空白を整え、ASR後処理向けの素テキストに整形する。"""
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u3000", " ").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text).strip()
    # カッコ内の脚注番号などを除去
    text = re.sub(r"（(?:PDF|Excel|Word|注|※)[^）]{0,40}）", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_clean_japanese_sentence(text: str, min_len: int = 28, max_len: int = 165) -> bool:
    """素テキストとして学習・評価に適したクリーン日本語文かを判定する。"""
    if not (min_len <= len(text) <= max_len):
        return False
    if URL_OR_ASCII_NOISE_RE.search(text):
        return False
    if any(ch in text for ch in ("\n", "\t", "｜", "《", "》", "［", "］", "※", "■", "◆", "○", "●", "▽", "△")):
        return False
    if FILLER_CONTAM_RE.search(text):
        return False
    if OLD_KANA_RE.search(text):
        return False
    # 箇条書き先頭・表記号・見出しを除外
    if re.match(r"^(?:\d+[.\)．、]|第[一二三四五六七八九十百千0-9]+|[・\-\*]|（[0-9一二三四五六七八九十]+）|[イロハニホヘト]\s)", text):
        return False
    # 日本語文字・ひらがな比率チェック（記号羅列や英数表を除外）
    ja_chars = len(JAPANESE_CHAR_RE.findall(text))
    hira_chars = len(re.findall(r"[ぁ-ん]", text))
    if ja_chars < len(text) * 0.72:
        return False
    if hira_chars < len(text) * 0.20:
        return False
    # 末尾が自然な文末（。！？ または体言/動詞終わりでも途切れ記号でない）
    if text[-1] in ("、", "・", ":", "：", "(", "（", "「", "『"):
        return False
    return True


def split_paragraphs_to_sentences(paragraphs: List[str]) -> List[str]:
    """段落リストから1〜2文単位のクリーン文を抽出する。"""
    out: List[str] = []
    for para in paragraphs:
        p = normalize_surface(para)
        if not p or SPEECH_META_RE.match(p):
            continue
        p = PAREN_SPEAKER_RE.sub("", p).strip()
        if not p:
            continue
        parts = [s.strip() for s in SENT_SPLIT_RE.split(p) if s.strip()]
        i = 0
        while i < len(parts):
            cur = parts[i]
            # 短い2文は連結して自然な発話長にする
            if len(cur) < 35 and i + 1 < len(parts) and len(cur) + len(parts[i + 1]) <= 145:
                cur = cur + parts[i + 1]
                i += 2
            else:
                i += 1
            if is_clean_japanese_sentence(cur):
                out.append(cur)
    return out


def fetch_digital_agency_speeches(
    max_pages: int = 180,
    target_sents: int = 6200,
    sleep_sec: float = 0.08,
) -> Tuple[List[dict], dict]:
    """デジタル庁 /speech/*（PDL1.0）から大臣等記者会見のクリーン文を収集する。"""
    speech_urls: List[str] = []
    seen_urls = set()
    for page in range(1, 5):
        sm_url = f"https://www.digital.go.jp/sitemap.xml?page={page}"
        try:
            xml = http_get_text(sm_url, timeout=15)
        except Exception as e:
            print(f"[warn] sitemap page={page} failed: {e}")
            continue
        locs = re.findall(r"<loc>(https://www\.digital\.go\.jp/speech/[^<]+)</loc>", xml)
        for u in locs:
            if "/en/" in u or u in seen_urls:
                continue
            seen_urls.add(u)
            speech_urls.append(u)

    speech_urls = sorted(set(speech_urls))[:max_pages]
    records: List[dict] = []
    fetched_pages = 0
    failed_pages = 0
    used_urls: List[str] = []

    for url in speech_urls:
        if len(records) >= target_sents:
            break
        try:
            page_html = http_get_text(url, timeout=12)
        except Exception:
            failed_pages += 1
            continue
        fetched_pages += 1
        m = re.search(r"<main[^>]*>(.*?)</main>", page_html, re.S)
        body = m.group(1) if m else page_html
        body = re.sub(r"<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", body, flags=re.S | re.I)
        paras = [re.sub(r"<[^>]+>", "", p) for p in re.findall(r"<p[^>]*>(.*?)</p>", body, re.S | re.I)]
        sents = split_paragraphs_to_sentences(paras)
        slug = url.rstrip("/").split("/")[-1]
        if sents:
            used_urls.append(url)
        for idx, s in enumerate(sents):
            records.append(
                {
                    "text": s,
                    "source": "digital_agency_speech",
                    "license": "PDL1.0",
                    "doc_id": f"digital_speech_{slug}",
                    "group_id": f"digital_speech:{slug}",
                    "source_url": url,
                    "sent_idx": idx,
                }
            )
        time.sleep(sleep_sec)

    meta = {
        "source": "digital_agency_speech",
        "license": "PDL1.0",
        "license_url": "https://www.digital.go.jp/copyright-policy",
        "attribution": "出典：「大臣等会見」（デジタル庁）（https://www.digital.go.jp/）を加工して作成（Japan Open Data Lab）",
        "sitemap_candidate_urls": len(seen_urls),
        "fetched_pages": fetched_pages,
        "failed_pages": failed_pages,
        "used_pages": len(used_urls),
        "sentence_count": len(records),
        "sample_urls": used_urls[:10],
    }
    return records, meta


def _extract_egov_sentences(node, out: List[str]) -> None:
    """e-Gov 法令 API v2 の JSON ツリーから Sentence テキストを再帰抽出する。"""
    if isinstance(node, dict):
        tag = node.get("tag")
        children = node.get("children", [])
        if tag == "Sentence":
            parts: List[str] = []
            for c in children:
                if isinstance(c, str):
                    parts.append(c)
                elif isinstance(c, dict) and c.get("tag") in ("Ruby", "Sub", "Sup"):
                    # ルビ親文字のみ抽出
                    for sub in c.get("children", []):
                        if isinstance(sub, str):
                            parts.append(sub)
            joined = "".join(parts)
            if joined:
                out.append(joined)
            return
        for c in children:
            _extract_egov_sentences(c, out)
    elif isinstance(node, list):
        for item in node:
            _extract_egov_sentences(item, out)


def fetch_egov_laws(
    target_laws: int = 45,
    target_sents: int = 2400,
    sleep_sec: float = 0.08,
) -> Tuple[List[dict], dict]:
    """e-Gov 法令 API v2（PDL1.0 / 著作権法第13条）から現代口語法律文を収集する。"""
    records: List[dict] = []
    used_laws: List[dict] = []
    seen_law_ids = set()

    # 平成〜令和の現代口語体法律を中心に取得
    candidate_laws: List[dict] = []
    for offset in (0, 200, 500, 1000, 1500):
        url = f"https://laws.e-gov.go.jp/api/2/laws?limit=100&offset={offset}&law_type=Act"
        try:
            data = json.loads(http_get_text(url, timeout=15))
        except Exception as e:
            print(f"[warn] egov list offset={offset} failed: {e}", flush=True)
            continue
        for item in data.get("laws", []):
            info = item.get("law_info", {})
            lid = info.get("law_id", "")
            lnum = info.get("law_num", "")
            if not lid or lid in seen_law_ids:
                continue
            if not any(era in lnum for era in ("令和", "平成")):
                continue
            seen_law_ids.add(lid)
            candidate_laws.append(
                {
                    "law_id": lid,
                    "law_num": lnum,
                    "title": item.get("revision_info", {}).get("law_title", ""),
                }
            )

    for law in candidate_laws[: target_laws * 3]:
        if len(used_laws) >= target_laws or len(records) >= target_sents:
            break
        lid = law["law_id"]
        url = f"https://laws.e-gov.go.jp/api/2/law_data/{lid}"
        try:
            ldata = json.loads(http_get_text(url, timeout=15))
        except Exception:
            continue
        raw_sents: List[str] = []
        _extract_egov_sentences(ldata.get("law_full_text", {}), raw_sents)
        clean_sents: List[str] = []
        for rs in raw_sents:
            s = normalize_surface(rs)
            if s.count("（") > 2:
                continue
            if is_clean_japanese_sentence(s, min_len=30, max_len=155):
                clean_sents.append(s)
        clean_sents = clean_sents[:45]
        if len(clean_sents) >= 5:
            used_laws.append({"law_id": lid, "title": law["title"], "count": len(clean_sents)})
            for idx, s in enumerate(clean_sents):
                records.append(
                    {
                        "text": s,
                        "source": "egov_law_v2",
                        "license": "PDL1.0",
                        "doc_id": f"egov_{lid}",
                        "group_id": f"egov_law:{lid}",
                        "source_url": f"https://laws.e-gov.go.jp/law/{lid}",
                        "sent_idx": idx,
                    }
                )
        time.sleep(sleep_sec)

    meta = {
        "source": "egov_law_v2",
        "license": "PDL1.0 / Copyright Act Art.13",
        "api_url": "https://laws.e-gov.go.jp/api/2/",
        "used_laws_count": len(used_laws),
        "sentence_count": len(records),
        "sample_laws": used_laws[:10],
    }
    return records, meta


def strip_aozora_markup(text: str) -> str:
    """青空文庫のルビ・注記記号を取り除き現代文字表現に整える。"""
    text = re.sub(r"《[^》]*》", "", text)
    text = re.sub(r"［＃[^］]*］", "", text)
    text = text.replace("｜", "")
    # 末尾の底本・入力注記ブロック以降を除去
    for marker in ("\n底本：", "\n入力：", "\n校正：", "\n※"):
        idx = text.find(marker)
        if idx > 100:
            text = text[:idx]
    return text


def load_aozora_modern_pd(
    aozora_path: Path,
    seed: int = 20261127,
    target_sents: int = 7200,
    max_per_work: int = 12,
) -> Tuple[List[dict], dict]:
    """著作権切れ・新字新仮名の青空文庫から現代的短文をサンプリングする。"""
    rng = random.Random(seed)
    candidates_by_work: List[Tuple[str, str, List[str]]] = []
    scanned_works = 0
    eligible_works = 0

    with gzip.open(aozora_path, "rt", encoding="utf-8") as f:
        for line in f:
            scanned_works += 1
            row = json.loads(line)
            m = row.get("meta", {})
            if (
                m.get("作品著作権フラグ") != "なし"
                or m.get("人物著作権フラグ") != "なし"
                or m.get("文字遣い種別") != "新字新仮名"
            ):
                continue
            eligible_works += 1
            wid = str(m.get("作品ID", f"w{scanned_works}"))
            author_id = str(m.get("人物ID", wid))
            raw_text = strip_aozora_markup(row.get("text", ""))
            paras = [p.strip() for p in raw_text.split("\n") if p.strip()]
            sents: List[str] = []
            for p in paras:
                p_norm = normalize_surface(p)
                for s in SENT_SPLIT_RE.split(p_norm):
                    s = s.strip()
                    if is_clean_japanese_sentence(s, min_len=28, max_len=150):
                        if not re.search(r"(?:なり|たり|けり|べし|ぬべし|給へ|給う|ませう|でせう)[。！？]?$", s):
                            sents.append(s)
                            if len(sents) >= max_per_work * 3:
                                break
                if len(sents) >= max_per_work * 3:
                    break
            if len(sents) >= 3:
                rng.shuffle(sents)
                candidates_by_work.append((wid, author_id, sents[:max_per_work]))
                # 必要数の3倍以上の作品候補が集まった時点で十分多様性があるため打ち切る
                if len(candidates_by_work) >= (target_sents // 4) * 3:
                    break

    rng.shuffle(candidates_by_work)
    records: List[dict] = []
    used_works = 0
    for wid, author_id, sents in candidates_by_work:
        if len(records) >= target_sents:
            break
        used_works += 1
        for idx, s in enumerate(sents):
            if len(records) >= target_sents:
                break
            records.append(
                {
                    "text": s,
                    "source": "aozora_bunko_pd",
                    "license": "Public Domain (Copyright-Expired, Shinji-Shinkana)",
                    "doc_id": f"aozora_{wid}",
                    "group_id": f"aozora_work:{wid}",
                    "author_id": author_id,
                    "sent_idx": idx,
                }
            )

    meta = {
        "source": "aozora_bunko_pd",
        "license": "Public Domain (作品著作権フラグ=なし & 人物著作権フラグ=なし & 新字新仮名)",
        "archive_path": str(aozora_path),
        "scanned_works": scanned_works,
        "eligible_modern_pd_works": eligible_works,
        "used_works": used_works,
        "sentence_count": len(records),
    }
    return records, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument("--aozora-path", default=str(DEFAULT_AOZORA_PATH))
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--max-speech-pages", type=int, default=180)
    ap.add_argument("--target-speech-sents", type=int, default=6200)
    ap.add_argument("--target-egov-sents", type=int, default=2400)
    ap.add_argument("--target-aozora-sents", type=int, default=7200)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] デジタル庁 大臣等記者会見 (PDL1.0) を収集中...", flush=True)
    speech_recs, speech_meta = fetch_digital_agency_speeches(
        max_pages=args.max_speech_pages,
        target_sents=args.target_speech_sents,
    )
    print(f"  -> {len(speech_recs)} 文 ({speech_meta['used_pages']} ページ)", flush=True)

    print("[2/3] e-Gov 法令 API v2 (PDL1.0) を収集中...", flush=True)
    egov_recs, egov_meta = fetch_egov_laws(target_sents=args.target_egov_sents)
    print(f"  -> {len(egov_recs)} 文 ({egov_meta['used_laws_count']} 法令)", flush=True)

    print("[3/3] 青空文庫（著作権切れ・新字新仮名）を抽出中...", flush=True)
    aozora_recs, aozora_meta = load_aozora_modern_pd(
        Path(args.aozora_path),
        seed=args.seed,
        target_sents=args.target_aozora_sents,
    )
    print(f"  -> {len(aozora_recs)} 文 ({aozora_meta['used_works']} 作品)")

    # 完全一致重複を跨ソースで除去
    all_recs = speech_recs + egov_recs + aozora_recs
    seen_texts = set()
    dedup_recs: List[dict] = []
    for r in all_recs:
        t = r["text"]
        if t in seen_texts:
            continue
        seen_texts.add(t)
        dedup_recs.append(r)

    pool_path = out_dir / "clean_pool.jsonl"
    with open(pool_path, "w", encoding="utf-8") as f:
        for r in dedup_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_source: Dict[str, int] = {}
    for r in dedup_recs:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1

    manifest = {
        "total_clean_sentences": len(dedup_recs),
        "dedup_removed": len(all_recs) - len(dedup_recs),
        "by_source": by_source,
        "seed": args.seed,
        "sources": [speech_meta, egov_meta, aozora_meta],
    }
    manifest_path = out_dir / "sources_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"total_clean_sentences": len(dedup_recs), "by_source": by_source}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
