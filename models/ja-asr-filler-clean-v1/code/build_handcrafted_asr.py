#!/usr/bin/env python3
"""手作業で作成した「素のASR風テキスト」80文の独立評価セットを生成・ロックする。

合成テンプレートとは一切独立して記述された自然な話し言葉・言いよどみ80文：
- 正常話し言葉 30文（標準10文 + ハードネガティブ20文）
- 自然な言いよどみ含有文 50文（フィラー20 / 繰り返し10 / 言い直し15 / 複合5）

学習やバイアス調整には一切使用せず、最終評価時に誤除去率・除去性能を確認する。
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disfluency_injector as di  # noqa: E402


def _make_item(
    idx: int,
    category: str,
    input_text: str,
    deletions: List[Tuple[str, str]],
) -> dict:
    """削除対象フレーズの組から正確な開始・終了文字位置を解決し不変条件を検証する。"""
    spans: List[dict] = []
    cursor = 0
    for frag, dtype in deletions:
        pos = input_text.find(frag, cursor)
        assert pos >= 0, f"部分文字列 '{frag}' が '{input_text}' の pos>={cursor} で見つかりません (idx={idx})"
        spans.append({"start": pos, "end": pos + len(frag), "type": dtype, "text": frag})
        cursor = pos + len(frag)
    clean_text = di.apply_deletions(input_text, spans)
    return {
        "id": f"handcrafted_{idx:03d}",
        "category": category,
        "input_text": input_text,
        "clean_text": clean_text,
        "spans": spans,
        "source": "handcrafted_asr",
    }


def build_handcrafted_items() -> List[dict]:
    # (category, input_text, [(削除フレーズ, 種別), ...])
    raw_specs = [
        # --- 1. 正常話し言葉：標準 10文 ---
        ("clean_normal", "おはようございます本日の定例会議を始めますよろしくお願いします", []),
        ("clean_normal", "先ほどお送りした見積書についてご確認いただけましたでしょうか", []),
        ("clean_normal", "来週の水曜日の午後二時から会議室で打ち合わせを予定しています", []),
        ("clean_normal", "お電話ありがとうございますカスタマーサポートの田中が承ります", []),
        ("clean_normal", "こちらの資料の三ページ目にあるグラフをご覧いただけますか", []),
        ("clean_normal", "明日の午前中は外出しておりますのでメールにてご連絡ください", []),
        ("clean_normal", "先月の売上データを集計しましたので今から画面に共有します", []),
        ("clean_normal", "ご質問やご不明な点がございましたら遠慮なくお知らせください", []),
        ("clean_normal", "駅前の新しいカフェが今日オープンしたみたいで行ってみたいです", []),
        ("clean_normal", "録音の状態は問題なさそうなのでこのままインタビューを続けます", []),

        # --- 2. 正常話し言葉：ハードネガティブ 20文 ---
        ("clean_hard", "あの時にお話しした企画の件ですが来月から動き出すことになりました", []),
        ("clean_hard", "その資料を会議が始まる前までに全員の机に配っておいてください", []),
        ("clean_hard", "この手順書どおりに操作すれば初めての方でも迷わず設定できます", []),
        ("clean_hard", "あの人の説明はとても分かりやすくて質問もしやすかったです", []),
        ("clean_hard", "最近の天気はまあまあ安定しているので屋外の作業もはかどります", []),
        ("clean_hard", "チームごとに課題がそれぞれ異なるため個別にヒアリングを行います", []),
        ("clean_hard", "いろいろな角度から検討した結果やはり最初の案が最適だと判断しました", []),
        ("clean_hard", "参加人数がどんどん増えているので広い会場へ変更した方がよさそうです", []),
        ("clean_hard", "午前の業務は九時から十二時までで昼休みを挟んで再開します", []),
        ("clean_hard", "今回の出張先は大阪ではなく福岡の本社ビルに変更になりました", []),
        ("clean_hard", "月曜日と火曜日の両日とも終日研修のため電話に出られません", []),
        ("clean_hard", "いやそれは予算の都合上難しいので別の方法を考えましょう", []),
        ("clean_hard", "ちょっと待ってください今手元で最新の数字を確認しています", []),
        ("clean_hard", "なんか昨日より空気がひんやりしていて秋らしくなりましたね", []),
        ("clean_hard", "わざわざ遠くまでお越しいただきありがとうございますどうぞおかけください", []),
        ("clean_hard", "だんだん操作に慣れてきたので作業時間も半分くらいに縮まりました", []),
        ("clean_hard", "もともと十月中に公開する予定でしたが品質確認のため延ばしました", []),
        ("clean_hard", "ときどき音声が途切れることがあるのでマイクの距離を近づけてください", []),
        ("clean_hard", "はっきりとした原因はまだ分かっておらず現在調査を進めています", []),
        ("clean_hard", "東京駅から新幹線で名古屋へ向かい午後の商談に参加します", []),

        # --- 3. 自然なフィラー含有 20文 ---
        ("filler", "えー本日の議題は三点ございます", [("えー", "FILLER")]),
        ("filler", "えーと明日の集合時間なんですが午前十時でよろしかったでしょうか", [("えーと", "FILLER")]),
        ("filler", "あのー少し確認したいことがあるんですけど今お時間よろしいですか", [("あのー", "FILLER")]),
        ("filler", "えっとですね来月のシフトについて相談があります", [("えっと", "FILLER")]),
        ("filler", "ええとこの書類の提出期限は今週の金曜日までとなっています", [("ええと", "FILLER")]),
        ("filler", "あー昨日のメールの件なんですけど先ほど返信をお送りしました", [("あー", "FILLER")]),
        ("filler", "そのー現場の方からは特に大きな問題は上がってきておりません", [("そのー", "FILLER")]),
        ("filler", "うーん個人的にはもう少しテスト期間を延ばした方がいいと思います", [("うーん", "FILLER")]),
        ("filler", "まー予算の範囲内でできることから順番に進めていきましょう", [("まー", "FILLER")]),
        ("filler", "えー、ただいまご紹介にあずかりました開発部の佐藤です。", [("えー、", "FILLER")]),
        ("filler", "昨日の会議ではえーと来期の採用計画について話し合いました", [("えーと", "FILLER")]),
        ("filler", "この機能につきましてはあのー来週のアップデートで対応する予定です", [("あのー", "FILLER")]),
        ("filler", "参加費は一人あたりえっと三千円を予定しております", [("えっと", "FILLER")]),
        ("filler", "ええと、まず最初のスライドをご覧いただけますでしょうか。", [("ええと、", "FILLER")]),
        ("filler", "えー今回の調査結果についてあー簡単にご報告いたします", [("えー", "FILLER"), ("あー", "FILLER")]),
        ("filler", "あのー、来週の予定なんですが、えっと、水曜日に変更できますか。", [("あのー、", "FILLER"), ("えっと、", "FILLER")]),
        ("filler", "受付は一階でえーと資料の配布は二階のロビーで行います", [("えーと", "FILLER")]),
        ("filler", "あーその件についてはすでに担当部署へ連絡を入れてあります", [("あーその", "FILLER")]),
        ("filler", "なんかこう全体の流れがまだイメージしづらい部分がありますね", [("なんかこう", "FILLER")]),
        ("filler", "えーっと最終的な判断は明日の朝イチで決めることになりました", [("えーっと", "FILLER")]),

        # --- 4. 自然な繰り返し（単語・語頭言いよどみ）10文 ---
        ("repeat", "今日は今日は天気が良くて過ごしやすい一日になりそうですね", [("今日は", "REPEAT")]),
        ("repeat", "そ、それで来週のスケジュールはどのように調整しましょうか", [("そ、", "REPEAT")]),
        ("repeat", "この数字をもう一度確認確認してから提出したいと思います", [("確認", "REPEAT")]),
        ("repeat", "きょ、今日の午後から別件の打ち合わせが入っております", [("きょ、", "REPEAT")]),
        ("repeat", "明日の明日の午前中に荷物が届く予定になっております", [("明日の", "REPEAT")]),
        ("repeat", "か、開発部のメンバーにも事前に共有しておきました", [("か、", "REPEAT")]),
        ("repeat", "資料は資料はすでにクラウド上にアップロードしてあります", [("資料は", "REPEAT")]),
        ("repeat", "よ、予約の変更は前日の夕方まで受け付けております", [("よ、", "REPEAT")]),
        ("repeat", "先ほどの先ほどの質問に対する回答を補足いたします", [("先ほどの", "REPEAT")]),
        ("repeat", "み、見積もりの内訳をもう一度見直してみましょう", [("み、", "REPEAT")]),

        # --- 5. 自然な言い直し（自己訂正）15文 ---
        ("repair", "会議は火曜日いや水曜日の午前十時からに変更になりました", [("火曜日いや", "REPAIR")]),
        ("repair", "参加人数は全部で五名じゃなくて八名で予約しています", [("五名じゃなくて", "REPAIR")]),
        ("repair", "集合場所は東京駅あいや品川駅の中央改札前になります", [("東京駅あいや", "REPAIR")]),
        ("repair", "開始時刻は十三時ではなくて十四時からスタートいたします", [("十三時ではなくて", "REPAIR")]),
        ("repair", "担当は営業部っていうか企画室の鈴木が受け持ちます", [("営業部っていうか", "REPAIR")]),
        ("repair", "締め切りは今月の十日失礼十五日まで延長されました", [("十日失礼", "REPAIR")]),
        ("repair", "昨日えーと一昨日の夕方にシステムメンテナンスが終わりました", [("昨日えーと", "REPAIR")]),
        ("repair", "資料の修正は午前中いや午後のうちに終わらせておきます", [("午前中いや", "REPAIR")]),
        ("repair", "在庫の数は三台じゃなくて五台まだ倉庫に残っています", [("三台じゃなくて", "REPAIR")]),
        ("repair", "今月の、いや来月の第一月曜日に全体朝礼を行います", [("今月の、いや", "REPAIR")]),
        ("repair", "書類の送付方法は郵送あいやメール添付でお送りします", [("郵送あいや", "REPAIR")]),
        ("repair", "昨年の実績と比べて今年は二割じゃなくて三割増えました", [("二割じゃなくて", "REPAIR")]),
        ("repair", "佐藤さんじゃなくて高橋さんに確認を取ってから進めます", [("佐藤さんじゃなくて", "REPAIR")]),
        ("repair", "三階いや四階の会議室Bで十時から説明会を開きます", [("三階いや", "REPAIR")]),
        ("repair", "四月いや五月の連休明けから新しい制度が始まります", [("四月いや", "REPAIR")]),

        # --- 6. 自然な複合（フィラー＋繰り返し／言い直し）5文 ---
        ("compound", "えー本日の会議は午前十時いや十一時から開始します", [("えー", "FILLER"), ("午前十時いや", "REPAIR")]),
        ("compound", "あのーそ、その資料は来週の月曜日までに仕上げます", [("あのー", "FILLER"), ("そ、", "REPEAT")]),
        ("compound", "えっと参加者は十名じゃなくて十二名で確定しました", [("えっと", "FILLER"), ("十名じゃなくて", "REPAIR")]),
        ("compound", "あー今日は今日は大阪ではなく名古屋へ出張します", [("あー", "FILLER"), ("今日は", "REPEAT")]),
        ("compound", "ええと来月いや再来月から新しい窓口が稼働する予定です", [("ええと", "FILLER"), ("来月いや", "REPAIR")]),
    ]
    assert len(raw_specs) == 80, f"件数想定外: {len(raw_specs)}"
    return [_make_item(i + 1, cat, txt, dels) for i, (cat, txt, dels) in enumerate(raw_specs)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/eval/handcrafted_asr.jsonl")
    ap.add_argument("--lock", default="data/eval/handcrafted-lock.json")
    args = ap.parse_args()

    items = build_handcrafted_items()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    raw_bytes = out_path.read_bytes()
    lock_info = {
        "file": str(out_path).replace("\\", "/"),
        "rows": len(items),
        "bytes": len(raw_bytes),
        "md5": hashlib.md5(raw_bytes).hexdigest(),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "category_counts": {
            cat: sum(1 for r in items if r["category"] == cat)
            for cat in ("clean_normal", "clean_hard", "filler", "repeat", "repair", "compound")
        },
    }
    Path(args.lock).write_text(json.dumps(lock_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(lock_info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
