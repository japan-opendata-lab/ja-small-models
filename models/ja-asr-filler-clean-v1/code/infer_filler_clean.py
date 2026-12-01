#!/usr/bin/env python3
"""第13号 ja-asr-filler-clean-v1: 推論ヘルパー（ONNX Runtime / PyTorch 両対応・長文分割対応）。

入力テキストをそのまま保護しつつ、フィラー・繰り返し・言い直しと判定された
不要部分のみを削除してクリーンなテキストを返す。削除以外の文字変更・要約・語順変更は行わない。

使い方:
  python code/infer_filler_clean.py --text "えー明日の会議は十時いや十一時から開始します"
  python code/infer_filler_clean.py --file input.txt --backend onnx
"""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# onnx パッケージとローカル onnx/ ディレクトリの名前衝突を回避
_CWD = str(Path.cwd().resolve())
sys.path = [p for p in sys.path if p not in ("", ".") and str(Path(p).resolve()) != _CWD]

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offsets_util as ou  # noqa: E402


class FillerCleaner:
    """ONNX Runtime または PyTorch による日本語 ASR フィラー・言い直し除去推論クラス。"""

    def __init__(
        self,
        model_dir: str = "runs/winner/final-baked",
        onnx_path: Optional[str] = "onnx/model_fp32.onnx",
        backend: str = "onnx",
        max_len: int = 256,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.max_len = max_len
        self.backend = backend

        if backend == "onnx":
            assert onnx_path is not None and Path(onnx_path).exists(), f"ONNX が見つかりません: {onnx_path}"
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.pt_model = None
        else:
            import torch
            from transformers import AutoModelForTokenClassification
            self.sess = None
            self.pt_model = AutoModelForTokenClassification.from_pretrained(str(self.model_dir))
            self.pt_model.eval()

    def _predict_chunk_logits(self, chunk: str) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        enc, offsets = ou.encode_with_offsets(self.tok, chunk, max_len=self.max_len)
        ids_np = np.array([enc["input_ids"]], dtype=np.int64)
        mask_np = np.array([enc["attention_mask"]], dtype=np.int64)
        tti_np = np.array([enc.get("token_type_ids", [0] * len(enc["input_ids"]))], dtype=np.int64)

        if self.backend == "onnx":
            logits = self.sess.run(
                None,
                {"input_ids": ids_np, "attention_mask": mask_np, "token_type_ids": tti_np},
            )[0][0]
        else:
            import torch
            with torch.no_grad():
                kwargs = {
                    "input_ids": torch.from_numpy(ids_np),
                    "attention_mask": torch.from_numpy(mask_np),
                }
                if "token_type_ids" in self.tok.model_input_names:
                    kwargs["token_type_ids"] = torch.from_numpy(tti_np)
                logits = self.pt_model(**kwargs).logits[0].numpy()
        return logits, offsets

    def predict_char_mask(self, text: str, window_chars: int = 180, overlap_chars: int = 40) -> Tuple[List[int], List[dict]]:
        """入力テキストに対する文字削除マスク（0/1）と検出スパン一覧を返す。長文は重なり分割。"""
        if not text:
            return [], []

        if len(text) <= window_chars:
            logits, offsets = self._predict_chunk_logits(text)
            pred_ids = logits.argmax(axis=-1).tolist()
            char_types = ou.token_preds_to_char_types(len(text), offsets, pred_ids)
            mask = [1 if t != "O" else 0 for t in char_types]
        else:
            # 長文ウィンドウ分割（中央寄りの予測を優先統合）
            n = len(text)
            best_score = [-1.0] * n
            char_types = ["O"] * n
            step = max(1, window_chars - overlap_chars)
            pos = 0
            while pos < n:
                end = min(n, pos + window_chars)
                chunk = text[pos:end]
                logits, offsets = self._predict_chunk_logits(chunk)
                pred_ids = logits.argmax(axis=-1).tolist()
                chunk_types = ou.token_preds_to_char_types(len(chunk), offsets, pred_ids)
                for ci in range(len(chunk)):
                    g_idx = pos + ci
                    # 境界端から遠いほど高い重みを与える
                    margin = min(ci, len(chunk) - 1 - ci)
                    if pos == 0 and ci < overlap_chars:
                        margin = window_chars
                    if end == n and ci >= len(chunk) - overlap_chars:
                        margin = window_chars
                    if margin > best_score[g_idx]:
                        best_score[g_idx] = float(margin)
                        char_types[g_idx] = chunk_types[ci]
                if end == n:
                    break
                pos += step
            mask = [1 if t != "O" else 0 for t in char_types]

        spans: List[dict] = []
        in_sp = False
        st = 0
        cur_t = "O"
        for i, (m, t) in enumerate(zip(mask, char_types)):
            if m and not in_sp:
                in_sp = True
                st = i
                cur_t = t
            elif not m and in_sp:
                spans.append({"start": st, "end": i, "type": cur_t, "text": text[st:i]})
                in_sp = False
        if in_sp:
            spans.append({"start": st, "end": len(text), "type": cur_t, "text": text[st:]})
        return mask, spans

    def clean(self, text: str) -> dict:
        mask, spans = self.predict_char_mask(text)
        return {
            "input_text": text,
            "clean_text": ou.apply_char_mask(text, mask),
            "deleted_spans": spans,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=None)
    ap.add_argument("--file", default=None)
    ap.add_argument("--model-dir", default="runs/winner/final-baked")
    ap.add_argument("--onnx", default="onnx/model_fp32.onnx")
    ap.add_argument("--backend", choices=["onnx", "pytorch"], default="onnx")
    args = ap.parse_args()

    cleaner = FillerCleaner(model_dir=args.model_dir, onnx_path=args.onnx, backend=args.backend)
    if args.text is not None:
        print(json.dumps(cleaner.clean(args.text), ensure_ascii=False, indent=2))
    elif args.file is not None:
        lines = [l.rstrip("\r\n") for l in open(args.file, encoding="utf-8") if l.strip()]
        for l in lines:
            print(json.dumps(cleaner.clean(l), ensure_ascii=False))
    else:
        samples = [
            "えー本日の会議は午前十時いや十一時から開始します",
            "あの資料を今日の午後までに確認しておいてください",
        ]
        for s in samples:
            print(json.dumps(cleaner.clean(s), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
