#!/usr/bin/env python3
"""ASR フィラー・繰り返し・言い直し注入エンジン & ルール定義 (injection_rules.json)。

重要:
- 注入辞書・確率・ASR句読点除去率・乱数シードを data/pilot/injection_rules.json に保存し、
  その設定を読み込んで決定論的に注入を実行する。
- 全件に対して apply_deletions(injected_text, gold_spans) == expected_clean_text を保証する。
"""
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fugashi

# 決定論的デフォルト設定（SPEC-v1.md と一致）
DEFAULT_RULES: dict = {
    "version": "v1",
    "seed": 20261127,
    "asr_punct_drop_prob": 0.70,
    "phenomenon_weights": {
        "clean": 0.35,
        "filler_only": 0.25,
        "repeat_only": 0.12,
        "repair_only": 0.15,
        "compound": 0.13,
    },
    # フィラー辞書（safe_before_noun=False のものは名詞直前への挿入を禁止し連体詞衝突を回避）
    "fillers": [
        {"text": "えー", "weight": 18, "safe_before_noun": True},
        {"text": "えーと", "weight": 15, "safe_before_noun": True},
        {"text": "えっと", "weight": 14, "safe_before_noun": True},
        {"text": "ええと", "weight": 10, "safe_before_noun": True},
        {"text": "あのー", "weight": 16, "safe_before_noun": True},
        {"text": "あー", "weight": 11, "safe_before_noun": True},
        {"text": "そのー", "weight": 8, "safe_before_noun": True},
        {"text": "うーん", "weight": 7, "safe_before_noun": True},
        {"text": "まー", "weight": 5, "safe_before_noun": True},
        {"text": "なんかこう", "weight": 4, "safe_before_noun": True},
        {"text": "えーっと", "weight": 6, "safe_before_noun": True},
        {"text": "あーその", "weight": 5, "safe_before_noun": True},
        {"text": "いやその", "weight": 4, "safe_before_noun": True},
        {"text": "というか", "weight": 3, "safe_before_noun": True},
        {"text": "なんていうか", "weight": 3, "safe_before_noun": True},
        {"text": "あの", "weight": 5, "safe_before_noun": False},
        {"text": "その", "weight": 4, "safe_before_noun": False},
    ],
    # 言い直し訂正マーカー（直後の正語への橋渡し語、誤語と結合して REPAIR スパンにする）
    "repair_markers": [
        {"text": "いや", "weight": 30},
        {"text": "あいや", "weight": 14},
        {"text": "じゃなくて", "weight": 22},
        {"text": "ではなくて", "weight": 10},
        {"text": "っていうか", "weight": 10},
        {"text": "失礼", "weight": 7},
        {"text": "えーと", "weight": 7},
    ],
    "repair_explicit_marker_prob": 0.85,
    # 言い直し候補カテゴリ
    "repair_categories": {
        "weekday": ["月曜日", "火曜日", "水曜日", "木曜日", "金曜日", "土曜日", "日曜日"],
        "month": ["1月", "2月", "3月", "4月", "5月", "6月", "7月", "8月", "9月", "10月", "11月", "12月"],
        "hour": ["9時", "10時", "11時", "12時", "13時", "14時", "15時", "16時", "17時", "18時"],
        "rel_day": ["昨日", "今日", "明日", "先週", "今週", "来週", "先月", "今月", "来月", "去年", "今年", "来年"],
        "place": ["東京", "大阪", "名古屋", "福岡", "札幌", "横浜", "神戸", "仙台", "京都", "広島"],
        "dept": ["開発部", "営業部", "総務課", "企画室", "経理部", "広報チーム", "法務部", "人事課", "運用チーム"],
        "person": ["佐藤", "鈴木", "高橋", "田中", "渡辺", "伊藤", "山本", "中村", "小林", "加藤", "吉田", "山田"],
        "general_nouns": [
            "計画", "予定", "報告", "連絡", "確認", "修正", "調査", "検討", "対応",
            "準備", "資料", "会議", "窓口", "制度", "方針", "内容", "手順", "結果",
            "仕様", "契約", "予算", "案件", "作業", "記録", "案内", "説明", "提出",
        ],
        "antonym_pairs": [
            ["午前", "午後"], ["増加", "減少"], ["増え", "減り"], ["引き上げ", "引き下げ"],
            ["拡大", "縮小"], ["開始", "終了"], ["前半", "後半"], ["上期", "下期"],
            ["男性", "女性"], ["東口", "西口"], ["北側", "南側"], ["一階", "二階"],
            ["左側", "右側"], ["大きい", "小さい"], ["高い", "低い"], ["早い", "遅い"],
            ["多い", "少ない"], ["長い", "短い"], ["明るい", "暗い"], ["新しい", "古い"],
            ["メール", "電話"], ["オンライン", "対面"], ["紙", "デジタル"], ["個人", "法人"],
            ["国内", "海外"], ["新規", "継続"], ["無料", "有料"], ["事前", "事後"],
            ["提出", "受領"], ["作成", "確認"], ["承認", "却下"], ["追加", "削除"],
            ["変更", "維持"], ["参加", "欠席"], ["予定", "実績"], ["目標", "現状"],
            ["資料", "報告書"], ["見積書", "請求書"], ["会議室", "窓口"],
        ],
    },
}


def save_rules(path: Path, rules: dict = DEFAULT_RULES) -> None:
    """注入ルール定義 JSON を保存する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")


def load_rules(path: Path) -> dict:
    """保存済み注入ルール JSON を読み込む。"""
    return json.loads(path.read_text(encoding="utf-8"))


def apply_deletions(text: str, spans: List[dict]) -> str:
    """文字オフセットスパンを text から削除した文字列を返す（不変条件検証兼用）。"""
    if not spans:
        return text
    ordered = sorted(spans, key=lambda s: (int(s["start"]), int(s["end"])))
    pieces: List[str] = []
    cur = 0
    for sp in ordered:
        st, ed = int(sp["start"]), int(sp["end"])
        assert 0 <= st < ed <= len(text), f"不正なスパン範囲: {(st, ed)} len={len(text)}"
        assert st >= cur, f"スパン重複または逆転: prev_end={cur}, start={st}"
        pieces.append(text[cur:st])
        cur = ed
    pieces.append(text[cur:])
    return "".join(pieces)


class DisfluencyInjector:
    """UniDic + fugashi に基づく決定論的 ASR フィラー・繰り返し・言い直し注入器。"""

    def __init__(self, rules: dict) -> None:
        self.rules = rules
        self.tagger = fugashi.Tagger()
        self.fillers = rules["fillers"]
        self.filler_weights = [f["weight"] for f in self.fillers]
        self.safe_noun_fillers = [f for f in self.fillers if f.get("safe_before_noun", True)]
        self.safe_noun_weights = [f["weight"] for f in self.safe_noun_fillers]
        self.repair_markers = rules["repair_markers"]
        self.repair_marker_weights = [m["weight"] for m in self.repair_markers]
        self.cats = rules["repair_categories"]

        # 対義語・類語ペアの双方向マップ
        self.pair_map: Dict[str, List[str]] = {}
        for a, b in self.cats["antonym_pairs"]:
            self.pair_map.setdefault(a, []).append(b)
            self.pair_map.setdefault(b, []).append(a)

        # リペア候補検索用の正規表現（長い語優先）
        all_repair_words = set(self.pair_map.keys())
        for k in ("weekday", "month", "hour", "rel_day", "place", "dept", "person"):
            all_repair_words.update(self.cats[k])
        self.word_to_pool: Dict[str, List[str]] = {}
        for k in ("weekday", "month", "hour", "rel_day", "place", "dept", "person"):
            pool = self.cats[k]
            for w in pool:
                self.word_to_pool[w] = [x for x in pool if x != w]
        for w, alts in self.pair_map.items():
            self.word_to_pool[w] = list(dict.fromkeys(self.word_to_pool.get(w, []) + alts))

        sorted_words = sorted(all_repair_words, key=len, reverse=True)
        self.repair_word_re = re.compile("|".join(re.escape(w) for w in sorted_words))
        self.num_unit_re = re.compile(
            r"(?<![0-9.])([1-9][0-9]{0,3}|[一二三四五六七八九十百]{1,3})([件名台回個枚円人割分日年間時月歳階%％倍])"
        )
        self.kanji_num_map = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
        self.num_to_kanji = {v: k for k, v in self.kanji_num_map.items()}
        self.general_nouns = self.cats.get("general_nouns", [])

    @staticmethod
    def _kata_to_hira(s: str) -> str:
        out = []
        for ch in s:
            code = ord(ch)
            if 0x30A1 <= code <= 0x30F6:
                out.append(chr(code - 0x60))
            else:
                out.append(ch)
        return "".join(out)

    def tokenize_with_offsets(self, text: str) -> List[dict]:
        """fugashi で単語境界・品詞・かな読みを取得する。"""
        tokens: List[dict] = []
        pos = 0
        for w in self.tagger(text):
            surf = w.surface
            if not surf:
                continue
            idx = text.find(surf, pos)
            if idx < 0:
                continue
            pos1 = getattr(w.feature, "pos1", "") or ""
            pos2 = getattr(w.feature, "pos2", "") or ""
            kana = getattr(w.feature, "kana", "") or getattr(w.feature, "pron", "") or ""
            tokens.append(
                {
                    "surface": surf,
                    "start": idx,
                    "end": idx + len(surf),
                    "pos1": pos1,
                    "pos2": pos2,
                    "kana": kana,
                }
            )
            pos = idx + len(surf)
        return tokens

    def maybe_drop_punct(self, text: str, rng: random.Random) -> Tuple[str, bool]:
        """ASR 生出力モードでは句読点（、。）を除去する。"""
        has_punct = True
        if rng.random() < self.rules["asr_punct_drop_prob"]:
            text = re.sub(r"[、。！？]", "", text)
            has_punct = False
        return text, has_punct

    def _choose_filler(self, rng: random.Random, before_noun: bool) -> str:
        if before_noun:
            return rng.choices(self.safe_noun_fillers, weights=self.safe_noun_weights, k=1)[0]["text"]
        return rng.choices(self.fillers, weights=self.filler_weights, k=1)[0]["text"]

    def _filler_insert_positions(self, text: str, tokens: List[dict]) -> List[Tuple[int, bool]]:
        """自然なフィラー挿入位置 (char_offset, is_before_noun) を返す。"""
        positions: List[Tuple[int, bool]] = []
        if tokens:
            positions.append((0, tokens[0]["pos1"] == "名詞"))
        # 読点直後・助詞や接続詞の直後・文節境界
        for i, tok in enumerate(tokens[:-1]):
            nxt = tokens[i + 1]
            # 語中・接尾辞・助動詞・助詞の直前には入れない
            if nxt["pos1"] in ("助詞", "助動詞", "接尾辞", "補助記号"):
                continue
            if tok["surface"] in ("、", "。") or tok["pos1"] in ("助詞", "接続詞", "感動詞"):
                off = nxt["start"]
                if 3 <= off <= len(text) - 4:
                    positions.append((off, nxt["pos1"] == "名詞"))
        # 重複オフセット除外
        seen = set()
        uniq: List[Tuple[int, bool]] = []
        for off, bn in positions:
            if off not in seen:
                seen.add(off)
                uniq.append((off, bn))
        return uniq

    def _find_repeat_candidates(self, text: str, tokens: List[dict]) -> List[dict]:
        """自然な単語繰り返し・文節反復・かな読み語頭反復の候補を返す。"""
        cands: List[dict] = []
        for i, tok in enumerate(tokens):
            surf = tok["surface"]
            st = tok["start"]
            if st < 0 or len(surf) < 2:
                continue
            if tok["pos1"] in ("助詞", "助動詞", "補助記号", "接尾辞"):
                continue
            if i > 0 and tokens[i - 1]["surface"] == surf:
                continue
            # パターンA: 単語全体反復（2-5文字）
            if 2 <= len(surf) <= 5:
                cands.append({"pos": st, "mode": "word", "surface": surf})
            # パターンB: 名詞 + 助詞(は/が/の/を/に/で) の2トークン文節反復
            if tok["pos1"] == "名詞" and i + 1 < len(tokens):
                nxt = tokens[i + 1]
                if nxt["pos1"] == "助詞" and nxt["surface"] in ("は", "が", "の", "を", "に", "で") and nxt["start"] == tok["end"]:
                    bunsetsu = surf + nxt["surface"]
                    if 2 <= len(bunsetsu) <= 6:
                        cands.append({"pos": st, "mode": "word", "surface": bunsetsu})
            # パターンC: かな読み先頭モーラ（または表層先頭1文字）による語頭言いよどみ
            hira = self._kata_to_hira(tok.get("kana", ""))
            if hira and re.match(r"^[ぁ-ん]", hira):
                mora = hira[:2] if (len(hira) >= 2 and hira[1] in "ゃゅょぁぃぅぇぉ") else hira[0]
                if mora not in ("っ", "ん", "ー"):
                    cands.append({"pos": st, "mode": "prefix", "prefix": mora, "surface": surf})
            elif re.match(r"^[ぁ-んァ-ヶ]", surf):
                prefix = surf[0]
                if prefix not in ("っ", "ん", "ー"):
                    cands.append({"pos": st, "mode": "prefix", "prefix": prefix, "surface": surf})
        return cands

    def _find_repair_candidates(self, text: str, tokens: List[dict], rng: random.Random) -> List[dict]:
        """言い直し（自己訂正）の挿入先となる語を抽出し誤り語候補を返す。"""
        cands: List[dict] = []
        # 1. 辞書登録語（曜日・月・時刻・地名・部署・人名・対義語）
        for m in self.repair_word_re.finditer(text):
            st, ed = m.start(), m.end()
            w = m.group(0)
            after = text[ed:ed + 4]
            before = text[max(0, st - 4):st]
            if after.startswith(("と", "や", "から", "まで", "ではなく", "じゃなくて", "より")):
                continue
            if before.endswith(("と", "や", "から")):
                continue
            alts = self.word_to_pool.get(w, [])
            if alts:
                cands.append({"pos": st, "target": w, "alts": alts, "allow_no_marker": True})

        # 2. 算用数字・漢数字 + 単位（80%単位同伴 / 20%数字のみ）
        for m in self.num_unit_re.finditer(text):
            st_num, ed_num = m.start(1), m.end(1)
            ed_full = m.end(2)
            num_str, unit_str = m.group(1), m.group(2)
            after = text[ed_full:ed_full + 5]
            if after.startswith(("から", "まで", "と", "や", "ではなく", "じゃなくて")):
                continue
            with_unit = rng.random() < 0.80
            if num_str.isdigit():
                val = int(num_str)
                deltas = [-3, -2, -1, 1, 2, 3, 5, 10]
                num_alts = [str(val + d) for d in deltas if val + d >= 1 and str(val + d) != num_str]
            elif num_str in self.kanji_num_map:
                val = self.kanji_num_map[num_str]
                num_alts = [self.num_to_kanji[val + d] for d in (-2, -1, 1, 2, 3) if (val + d) in self.num_to_kanji]
            else:
                num_alts = []
            if num_alts:
                alts = [f"{na}{unit_str}" for na in num_alts] if with_unit else num_alts
                cands.append({"pos": st_num, "target": num_str + unit_str, "alts": alts, "allow_no_marker": True})

        # 3. 汎用自立名詞フォールバック（辞書・数値が見つからない文向け、明示的マーカー必須）
        if not cands and self.general_nouns:
            for tok in tokens:
                surf = tok["surface"]
                st, ed = tok["start"], tok["end"]
                if tok["pos1"] != "名詞" or tok["pos2"] not in ("普通名詞", "固有名詞"):
                    continue
                if not (2 <= len(surf) <= 4):
                    continue
                if re.search(r"[こともののためよう]$", surf):
                    continue
                after = text[ed:ed + 4]
                if after.startswith(("と", "や", "ではなく", "じゃなくて")):
                    continue
                alts = [n for n in self.general_nouns if n != surf]
                if alts:
                    cands.append({"pos": st, "target": surf, "alts": alts, "allow_no_marker": False})

        # 同一位置の重複を排除
        by_pos: Dict[int, dict] = {}
        for c in cands:
            if c["pos"] not in by_pos or len(c["target"]) > len(by_pos[c["pos"]]["target"]):
                by_pos[c["pos"]] = c
        return list(by_pos.values())

    def inject_sentence(
        self,
        raw_clean_text: str,
        phenomenon: str,
        rng: random.Random,
    ) -> dict:
        """1文に指定現象を注入し、(input_text, clean_text, spans) を厳密整合で返す。"""
        base_text, has_punct = self.maybe_drop_punct(raw_clean_text, rng)
        if phenomenon == "clean":
            return {
                "input_text": base_text,
                "clean_text": base_text,
                "spans": [],
                "phenomenon": "clean",
                "has_punct": has_punct,
            }

        tokens = self.tokenize_with_offsets(base_text)
        # 挿入アクション (pos, insert_str, label_type) を構築（同一 pos 衝突を避ける）
        insertions: List[Tuple[int, str, str]] = []
        used_positions = set()

        def add_insertion(pos: int, ins_str: str, label_type: str) -> bool:
            if not ins_str:
                return False
            # 同じオフセットや1文字隣との干渉を避ける
            if any(abs(pos - p) <= 1 for p in used_positions):
                return False
            used_positions.add(pos)
            insertions.append((pos, ins_str, label_type))
            return True

        want_filler = phenomenon in ("filler_only", "compound")
        want_repeat = phenomenon in ("repeat_only", "compound")
        want_repair = phenomenon in ("repair_only", "compound")

        if phenomenon == "compound":
            # 複合は 2〜3 現象の組み合わせを多様に選ぶ
            combo = rng.choice(["filler+repair", "filler+repeat", "repeat+repair", "filler+filler"])
            want_filler = "filler" in combo
            want_repeat = "repeat" in combo
            want_repair = "repair" in combo
        else:
            combo = phenomenon

        # 1. REPAIR 挿入
        if want_repair:
            rcands = self._find_repair_candidates(base_text, tokens, rng)
            if rcands:
                chosen = rng.choice(rcands)
                wrong = rng.choice(chosen["alts"])
                use_marker = (not chosen.get("allow_no_marker", False)) or (
                    rng.random() < self.rules["repair_explicit_marker_prob"]
                )
                if use_marker:
                    marker = rng.choices(
                        self.repair_markers, weights=self.repair_marker_weights, k=1
                    )[0]["text"]
                    sep_before = "、" if (has_punct and rng.random() < 0.45) else ""
                    sep_after = "、" if (has_punct and rng.random() < 0.35) else ""
                    ins_text = f"{wrong}{sep_before}{marker}{sep_after}"
                else:
                    # マーカーなし直接言い直し（数値・時刻・曜日ペアに限定し読点付きまたは直結）
                    sep = "、" if (has_punct or rng.random() < 0.65) else ""
                    ins_text = f"{wrong}{sep}"
                add_insertion(chosen["pos"], ins_text, "REPAIR")

        # 2. REPEAT 挿入
        if want_repeat:
            rep_cands = self._find_repeat_candidates(base_text, tokens)
            if rep_cands:
                rc = rng.choice(rep_cands)
                if rc["mode"] == "prefix":
                    sep = "、" if (has_punct or rng.random() < 0.55) else ""
                    ins_text = f"{rc['prefix']}{sep}"
                    add_insertion(rc["pos"], ins_text, "REPEAT")
                else:
                    # 単語反復（30%で間に短いフィラーを挟む：複合的言いよどみ）
                    if phenomenon in ("repeat_only", "compound") and rng.random() < 0.25:
                        mid_filler = self._choose_filler(rng, before_noun=False)
                        if add_insertion(rc["pos"], rc["surface"], "REPEAT"):
                            # 同一箇所直後にフィラーを続けて並べる特殊挿入はオフセット順序を保つため結合せず別記
                            insertions[-1] = (rc["pos"], rc["surface"] + "\x00" + mid_filler, "REPEAT+FILLER")
                    else:
                        sep = "、" if (has_punct and rng.random() < 0.4) else ""
                        add_insertion(rc["pos"], rc["surface"] + sep, "REPEAT")

        # 3. FILLER 挿入
        if want_filler or (not insertions and phenomenon != "clean"):
            f_cands = self._filler_insert_positions(base_text, tokens)
            if f_cands:
                n_fillers = 2 if (combo == "filler+filler" or (phenomenon == "filler_only" and rng.random() < 0.32)) else 1
                rng.shuffle(f_cands)
                added = 0
                for pos, before_noun in f_cands:
                    if added >= n_fillers:
                        break
                    f_str = self._choose_filler(rng, before_noun=before_noun)
                    sep = "、" if (has_punct and rng.random() < 0.65) else ""
                    if add_insertion(pos, f_str + sep, "FILLER"):
                        added += 1

        # いずれも候補がなく挿入できなかった場合は clean として扱う（不整合防止）
        if not insertions:
            return {
                "input_text": base_text,
                "clean_text": base_text,
                "spans": [],
                "phenomenon": "clean_fallback",
                "has_punct": has_punct,
            }

        # オフセット昇順に文字列を組み立て、新座標の spans を記録
        insertions.sort(key=lambda x: x[0])
        out_parts: List[str] = []
        spans: List[dict] = []
        orig_cur = 0
        new_len = 0

        for pos, ins_str, ltype in insertions:
            seg = base_text[orig_cur:pos]
            out_parts.append(seg)
            new_len += len(seg)
            orig_cur = pos

            if ltype == "REPEAT+FILLER":
                rep_part, fil_part = ins_str.split("\x00", 1)
                spans.append(
                    {"start": new_len, "end": new_len + len(rep_part), "type": "REPEAT", "text": rep_part}
                )
                out_parts.append(rep_part)
                new_len += len(rep_part)
                spans.append(
                    {"start": new_len, "end": new_len + len(fil_part), "type": "FILLER", "text": fil_part}
                )
                out_parts.append(fil_part)
                new_len += len(fil_part)
            else:
                spans.append(
                    {"start": new_len, "end": new_len + len(ins_str), "type": ltype, "text": ins_str}
                )
                out_parts.append(ins_str)
                new_len += len(ins_str)

        tail = base_text[orig_cur:]
        out_parts.append(tail)
        injected_text = "".join(out_parts)

        # 厳密不変条件アサーション
        reconstructed = apply_deletions(injected_text, spans)
        assert reconstructed == base_text, (
            f"注入復元不一致:\n  base={base_text}\n  inj ={injected_text}\n  rec ={reconstructed}\n  spans={spans}"
        )

        # 実際の現象種別タグ確定
        actual_types = sorted({sp["type"] for sp in spans})
        if len(actual_types) > 1:
            actual_phenom = "compound"
        elif actual_types == ["FILLER"]:
            actual_phenom = "filler_only"
        elif actual_types == ["REPEAT"]:
            actual_phenom = "repeat_only"
        elif actual_types == ["REPAIR"]:
            actual_phenom = "repair_only"
        else:
            actual_phenom = "clean"

        return {
            "input_text": injected_text,
            "clean_text": base_text,
            "spans": spans,
            "phenomenon": actual_phenom,
            "has_punct": has_punct,
        }
