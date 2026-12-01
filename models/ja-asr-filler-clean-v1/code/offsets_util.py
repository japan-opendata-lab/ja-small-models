#!/usr/bin/env python3
"""第13号 ja-asr-filler-clean-v1 用 文字オフセット整列・7クラス BIO 変換・復号ユーティリティ。

`tohoku-nlp/bert-base-japanese-v3` (MeCab + WordPiece) および
`tohoku-nlp/bert-base-japanese-char-v3` (MeCab + CharacterTokenizer) の双方に対応し、
入力テキストの厳密な文字オフセット (start, end) とトークン列の 7 クラス BIO ラベルを相互変換する。
"""
import re
import unicodedata
from typing import Dict, List, Tuple

LABELS: List[str] = [
    "O",
    "B-FILLER",
    "I-FILLER",
    "B-REPEAT",
    "I-REPEAT",
    "B-REPAIR",
    "I-REPAIR",
]
LABEL2ID: Dict[str, int] = {lbl: i for i, lbl in enumerate(LABELS)}
ID2LABEL: Dict[int, str] = {i: lbl for i, lbl in enumerate(LABELS)}
LABEL_TO_TYPE: Dict[int, str] = {
    0: "O",
    1: "FILLER",
    2: "FILLER",
    3: "REPEAT",
    4: "REPEAT",
    5: "REPAIR",
    6: "REPAIR",
}


def _clusters(text: str) -> List[str]:
    """書記素クラスタ単位で分割する（結合文字・半角濁点対応）。"""
    clusters: List[str] = []
    cur = ""
    for ch in text:
        if cur and (
            unicodedata.combining(ch)
            or unicodedata.category(ch) in ("Mn", "Me", "Mc")
            or ch in ("\uff9e", "\uff9f")
        ):
            cur += ch
        else:
            if cur:
                clusters.append(cur)
            cur = ch
    if cur:
        clusters.append(cur)
    return clusters


def nfkc_with_map(text: str) -> Tuple[str, List[int], List[int]]:
    """書記素クラスタ単位で NFKC 正規化し、元テキストの文字範囲への逆対応表を返す。"""
    norm_parts: List[str] = []
    start_map: List[int] = []
    end_map: List[int] = []
    pos = 0
    for cl in _clusters(text):
        n = unicodedata.normalize("NFKC", cl)
        if not n:
            pos += len(cl)
            continue
        for _ in n:
            start_map.append(pos)
            end_map.append(pos + len(cl))
        norm_parts.append(n)
        pos += len(cl)
    return "".join(norm_parts), start_map, end_map


def _encode_slow_bert_japanese(tok, text: str, max_len: int) -> Tuple[dict, List[Tuple[int, int]]]:
    """BertJapaneseTokenizer（WordPiece / CharacterTokenizer 両対応）のオフセット付きエンコード。"""
    norm, start_map, end_map = nfkc_with_map(text)
    specials = sorted(tok.all_special_tokens, key=len, reverse=True)
    sp_re = (
        re.compile("(" + "|".join(re.escape(s) for s in specials) + ")")
        if specials
        else None
    )
    segments = sp_re.split(norm) if sp_re else [norm]
    sp_set = set(specials)
    unk = tok.unk_token
    is_char_subword = type(tok.subword_tokenizer).__name__ == "CharacterTokenizer"

    tokens: List[str] = []
    offsets: List[Tuple[int, int]] = []
    pos = 0

    for seg in segments:
        if not seg:
            continue
        if seg in sp_set:
            idx = norm.find(seg, pos)
            if idx >= 0:
                pos = idx + len(seg)
            tokens.append(seg)
            offsets.append((0, 0))
            continue

        words = tok.word_tokenizer.tokenize(seg, never_split=tok.all_special_tokens)
        for word in words:
            idx = norm.find(word, pos)
            if idx < 0:
                subwords = tok.subword_tokenizer.tokenize(word)
                for sw in subwords:
                    tokens.append(sw)
                    offsets.append((0, 0))
                continue

            word_start_orig = start_map[idx]
            word_end_orig = end_map[idx + len(word) - 1]
            subwords = tok.subword_tokenizer.tokenize(word)

            if subwords == [unk]:
                tokens.append(unk)
                offsets.append((word_start_orig, word_end_orig))
            elif is_char_subword:
                # CharacterTokenizer は word 内の非空白文字を1文字ずつ（未知文字は [UNK]）返す
                wpos = 0
                for sw in subwords:
                    if sw == unk:
                        # word 内の現在文字1文字分に対応させる
                        while wpos < len(word) and word[wpos].isspace():
                            wpos += 1
                        if wpos < len(word):
                            ni = idx + wpos
                            tokens.append(sw)
                            offsets.append((start_map[ni], end_map[ni]))
                            wpos += 1
                        else:
                            tokens.append(sw)
                            offsets.append((word_start_orig, word_end_orig))
                    else:
                        sub_pos = word.find(sw, wpos)
                        if sub_pos < 0:
                            tokens.append(sw)
                            offsets.append((word_start_orig, word_end_orig))
                        else:
                            s_ni = idx + sub_pos
                            e_ni = s_ni + len(sw) - 1
                            tokens.append(sw)
                            offsets.append((start_map[s_ni], end_map[e_ni]))
                            wpos = sub_pos + len(sw)
            else:
                wpos = 0
                for sw in subwords:
                    surf = sw[2:] if sw.startswith("##") else sw
                    sub_pos = word.find(surf, wpos)
                    if sub_pos < 0:
                        tokens.append(sw)
                        offsets.append((word_start_orig, word_end_orig))
                    else:
                        s_ni = idx + sub_pos
                        e_ni = s_ni + len(surf) - 1
                        tokens.append(sw)
                        offsets.append((start_map[s_ni], end_map[e_ni]))
                        wpos = sub_pos + len(surf)

            pos = idx + len(word)

    max_content = max_len - 2
    tokens = tokens[:max_content]
    offsets = offsets[:max_content]

    full_tokens = [tok.cls_token] + tokens + [tok.sep_token]
    full_offsets = [(0, 0)] + offsets + [(0, 0)]
    input_ids = tok.convert_tokens_to_ids(full_tokens)
    attention_mask = [1] * len(input_ids)

    enc = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if "token_type_ids" in getattr(tok, "model_input_names", []):
        enc["token_type_ids"] = [0] * len(input_ids)
    return enc, full_offsets


def encode_with_offsets(tok, text: str, max_len: int = 256) -> Tuple[dict, List[Tuple[int, int]]]:
    """Fast / Slow 双方のトークナイザに対し文字オフセット付きエンコードを返す。"""
    if getattr(tok, "is_fast", False):
        enc = tok(
            text,
            truncation=True,
            max_length=max_len,
            return_offsets_mapping=True,
        )
        offsets = [tuple(x) for x in enc.pop("offset_mapping")]
        return dict(enc), offsets
    return _encode_slow_bert_japanese(tok, text, max_len=max_len)


def align_spans_to_tokens(
    text: str,
    offsets: List[Tuple[int, int]],
    spans: List[dict],
) -> List[int]:
    """文字スパン一覧（type in FILLER/REPEAT/REPAIR）を 7 クラス BIO トークンラベルへ整列する。"""
    n_chars = len(text)
    char_type: List[str] = ["O"] * n_chars
    char_span_id: List[int] = [-1] * n_chars
    for sid, sp in enumerate(spans):
        st, ed = int(sp["start"]), int(sp["end"])
        stype = str(sp["type"])
        for ci in range(max(0, st), min(n_chars, ed)):
            char_type[ci] = stype
            char_span_id[ci] = sid

    labels: List[int] = []
    prev_span_id = -1
    for a, b in offsets:
        if b <= a:
            labels.append(-100)
            prev_span_id = -1
            continue
        # トークン範囲内で削除ラベルに該当する文字を多数決/包含判定（完全一致優先、過半数で採用）
        counts: Dict[int, int] = {}
        span_len = b - a
        for ci in range(max(0, a), min(n_chars, b)):
            sid = char_span_id[ci]
            if sid >= 0:
                counts[sid] = counts.get(sid, 0) + 1
        if not counts:
            labels.append(0)
            prev_span_id = -1
            continue
        best_sid, best_ov = max(counts.items(), key=lambda x: x[1])
        # トークンの半分以上が削除スパンに属する場合のみ削除ラベル（巻き込み誤除去防止）
        if best_ov * 2 >= span_len:
            stype = spans[best_sid]["type"]
            prefix = "I-" if best_sid == prev_span_id else "B-"
            labels.append(LABEL2ID[f"{prefix}{stype}"])
            prev_span_id = best_sid
        else:
            labels.append(0)
            prev_span_id = -1
    return labels


def token_preds_to_char_mask(
    text_len: int,
    offsets: List[Tuple[int, int]],
    pred_ids: List[int],
) -> List[int]:
    """予測トークンラベル列（0=O, 1..6=削除）を文字単位 0/1 削除マスクへ復元する。"""
    char_del = [0] * text_len
    for (a, b), lid in zip(offsets, pred_ids):
        if b <= a or lid <= 0:
            continue
        for ci in range(max(0, a), min(text_len, b)):
            char_del[ci] = 1
    return char_del


def token_preds_to_char_types(
    text_len: int,
    offsets: List[Tuple[int, int]],
    pred_ids: List[int],
) -> List[str]:
    """予測トークンラベル列を文字単位ラベル ('O'/'FILLER'/'REPEAT'/'REPAIR') へ復元する。"""
    char_types = ["O"] * text_len
    for (a, b), lid in zip(offsets, pred_ids):
        if b <= a or lid <= 0:
            continue
        t = LABEL_TO_TYPE.get(int(lid), "O")
        for ci in range(max(0, a), min(text_len, b)):
            char_types[ci] = t
    return char_types


def apply_char_mask(text: str, char_del: List[int]) -> str:
    """文字単位 0/1 削除マスクを適用してクリーン文字列を生成する（削除以外の改変不可）。"""
    return "".join(ch for ch, d in zip(text, char_del) if not d)


def mask_to_spans(char_del: List[int]) -> List[Tuple[int, int]]:
    """文字単位 0/1 削除マスクから連続削除スパン [(start, end), ...] を抽出する。"""
    spans: List[Tuple[int, int]] = []
    in_span = False
    st = 0
    for i, d in enumerate(char_del):
        if d and not in_span:
            in_span = True
            st = i
        elif not d and in_span:
            spans.append((st, i))
            in_span = False
    if in_span:
        spans.append((st, len(char_del)))
    return spans
