#!/usr/bin/env python3
"""商用クリーンな自作合成口語文およびハードネガティブ正常文を生成する。

分割間のテンプレートリークを防ぐため、train / dev / sealed-test ごとに
完全に独立したテンプレート群（template_family_id）を用意して生成する。
"""
import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple


SLOTS = {
    "person": [
        "佐藤さん", "鈴木さん", "高橋さん", "田中さん", "渡辺さん", "伊藤さん",
        "山本さん", "中村さん", "小林さん", "加藤さん", "吉田さん", "山田さん",
        "佐々木さん", "山口さん", "松本さん", "井上さん",
    ],
    "dept": [
        "開発部", "営業部", "総務課", "企画室", "経理部", "広報チーム",
        "法務部", "運用チーム", "カスタマーサポート", "人事課",
        "品質管理部", "調達課", "情報システム室", "マーケティング部",
    ],
    "place": [
        "東京", "大阪", "名古屋", "福岡", "札幌", "横浜", "神戸", "仙台",
        "会議室A", "第2会議室", "オンライン", "受付窓口", "本社ビル", "駅前支店",
        "京都", "広島", "大宮", "新宿",
    ],
    "thing": [
        "資料", "報告書", "見積書", "議事録", "スケジュール表", "提案書",
        "アンケート結果", "確認リスト", "設計書", "手順書", "契約書案", "予算案",
        "仕様書", "名簿", "請求書", "実施計画書",
    ],
    "topic": [
        "新サービスの導入", "来月の展示会", "システムの更新", "予算の見直し",
        "研修のスケジュール", "品質改善の取り組み", "窓口対応の改善",
        "セキュリティ点検", "配送ルートの見直し", "店舗のリニューアル",
        "業務マニュアルの改訂", "採用活動の進め方", "顧客満足度調査", "在庫管理の効率化",
    ],
    "day": ["月曜日", "火曜日", "水曜日", "木曜日", "金曜日"],
    "month": ["1月", "2月", "3月", "4月", "5月", "6月", "7月", "8月", "9月", "10月", "11月", "12月"],
    "time1": ["9時", "10時", "11時", "13時", "14時", "15時", "16時"],
    "time2": ["10時", "11時", "12時", "15時", "16時", "17時", "18時"],
    "num": ["2", "3", "4", "5", "6", "8", "10", "12", "15", "20", "30"],
    "num2": ["3", "5", "7", "10", "15", "25", "40", "50"],
    "adj": ["新しい", "前回の", "今回の", "現行の", "最新の", "共通の", "専用の", "正式な", "仮の", "暫定の"],
    "timing": ["昨日", "先週", "先月", "今週", "来週", "明日", "今朝", "先ほど", "午前中", "夕方"],
}


# 各分割で互いに排他なテンプレート群（口語文・ハードネガティブ文の両方を含む）
TEMPLATES_BY_SPLIT: Dict[str, Dict[str, List[str]]] = {
    "train": {
        "regular": [
            "{topic}については{day}の{time1}から{place}で打ち合わせを行います。",
            "{person}から受け取った{thing}を確認してから関係各所へ共有します。",
            "先ほど{dept}の方と話して今月中に{thing}をまとめることになりました。",
            "{month}の予定表を見直したところ{num}件ほど調整が必要な項目がありました。",
            "今日の午後は{place}へ移動するので連絡はメールか電話でお願いします。",
            "今朝の時点で参加希望者が{num}名に達したため会場を広い部屋へ移します。",
            "{thing}の修正版は{day}の夕方までに共有フォルダへアップロードしておきます。",
            "お客様からの問い合わせが先週より増えているので{dept}でも体制を整えます。",
            "次回の定例会では{topic}の進捗状況と課題について順番に報告してもらいます。",
            "配送の遅延を防ぐために明日からは午前中のうちに梱包作業を終わらせます。",
            "システム停止の影響はありませんでしたが念のためログを最後まで確認しました。",
            "{place}の支店とつないで{time1}からオンラインで接続テストを実施する予定です。",
            "予算の上限を超えない範囲で新しい備品を{num}台ほど追加購入する方向です。",
            "アンケートの集計結果が出ましたので次の会議で詳しい数字をご説明します。",
        ],
        "hard_negative": [
            "あの件については{timing}のうちに{person}へ引き継ぎを完了しています。",
            "その{adj}{thing}を{day}の{time1}までに印刷して机の上に並べておいてください。",
            "この画面に表示されている{adj}項目をクリックすると{thing}の詳細が開きます。",
            "あのとき{place}で撮影した写真が{dept}の広報パンフレットに採用されました。",
            "今年の{dept}の成績は{timing}に比べてまあまあ良い水準で推移していると思います。",
            "{topic}の進み具合は{dept}ごとにそれぞれ違うので無理のないペースで進めましょう。",
            "会議ではいろいろな意見が出ましたが最終的には{person}の案で進めることになりました。",
            "{timing}から気温がだんだん下がってきたので体調管理に気をつけながら作業します。",
            "{topic}への応募数が次々と増えており予定より早く締め切る可能性が出てきました。",
            "{day}の午前中は{time1}から{time2}まで{place}で研修を受けることになっています。",
            "会場は{place}ではなく{place}にある多目的ホールに変更となりました。",
            "{day}と{day}の両日とも{place}へ外出しているため折り返しご連絡します。",
            "いや{topic}については今のままでは難しいため{person}と再検討させてください。",
            "{adj}{thing}の表記に不備がないか{person}と二人ではっきり確認します。",
            "もともと{num}日の予定でしたが{dept}の工程を見直して少し前倒しにしました。",
            "{place}ではときどき通信が不安定になるため大事な作業は手元にも保存します。",
        ],
    },
    "dev": {
        "regular": [
            "{dept}で進めている{topic}は来週の{day}に中間レビューを迎えます。",
            "{timing}の会議で決まったとおり{adj}{thing}を{month}から運用する方針です。",
            "{person}が作成した見本を見ながら{thing}の抜け漏れがないか点検しました。",
            "{day}の午後の部は{time1}に開始しますので開始{num}分前には席に着いてください。",
            "{topic}の見直しによって作業時間が一日あたり{num}分ほど短縮できる見込みです。",
            "{place}の混雑を緩和するため案内板の配置を入り口付近に変更しました。",
            "{place}での現地調査が無事に終わったので{dept}へ戻って記録をまとめます。",
            "{adj}登録手続きには本人確認の{thing}が必要になりますので事前にご用意ください。",
        ],
        "hard_negative": [
            "あの日の{place}は快晴で{topic}のイベントも予定どおり滞りなく実施できました。",
            "その点に関しては{timing}に{dept}の責任者からも同様の指摘を受けました。",
            "この{adj}手続きを済ませておけば{month}以降も自動的に更新が継続されます。",
            "{dept}に届いた機器の使い心地はまあまあ快適で{person}にも好評です。",
            "担当者ごとに仕事の内容はさまざまですが{adj}基準に沿って記録を残しています。",
            "{timing}から経験を重ねるにつれて{dept}の対応スピードがどんどん速くなりました。",
            "{adj}{thing}の確認作業は{time1}から{time2}までの間に済ませておく必要があります。",
            "提出先は{dept}ではなく{place}にある受付カウンターに変更されました。",
            "いや{timing}の条件のままでは契約を結べないため{person}と再交渉します。",
            "わざわざ{place}の倉庫まで取りに行かなくても予備の{thing}がここにあります。",
        ],
    },
    "sealed": {
        "regular": [
            "{month}の計画に向けて{dept}のメンバー全員で{topic}の優先順位を整理しました。",
            "{month}に予定している{place}の点検作業では建物の電源を一時的に切り替えます。",
            "{timing}に{place}から連絡が入り予定していた{thing}が無事に到着したそうです。",
            "{topic}の改善策を取り入れたことで{dept}の入力ミスが{num}割ほど減少しました。",
            "{place}での説明会への申し込みは{day}の{time1}をもって受け付けを終了します。",
            "手元の{thing}と画面に表示された{month}の数値が一致しているか順番に照合します。",
            "{person}が取りまとめた{adj}{thing}をもとに{topic}の工程を組み立てました。",
            "{place}から参加される方向けに{day}の{time1}から中継映像の配信テストを行います。",
        ],
        "hard_negative": [
            "あの場所で開かれた{topic}の交流会には{dept}からも多くの関係者が参加しました。",
            "その{adj}{thing}の控えは{place}にある書庫の下段にまとめて保管してあります。",
            "このまま{timing}の調子で順調に進めば{month}の期限より早く納品できそうです。",
            "{person}が作った試作品の仕上がりはまあまあ満足できる水準に達していると感じます。",
            "{dept}の担当者からはそれぞれ異なる視点の質問が寄せられ活発な議論になりました。",
            "{topic}の準備を進めていくうちに具体的な課題がだんだん明確になってきました。",
            "{place}の相談窓口の営業時間は{time1}から{time2}までと案内されています。",
            "開催地は{place}ではなく{month}に別の{place}へ移動して行う計画です。",
            "いや{num}万円の予算では採算が合わないため{person}に見積もりを出し直してもらいます。",
            "たまたま{day}に二つの会議が重なったため{dept}と担当者を分けて出席しました。",
        ],
    },
}


def fill_template(tpl: str, rng: random.Random) -> str:
    """テンプレート中のスロットを決定論的に埋める。重複回避も行う。"""
    t1 = rng.choice(SLOTS["time1"])
    t2_candidates = [t for t in SLOTS["time2"] if int(t[:-1]) > int(t1[:-1])]
    t2 = rng.choice(t2_candidates) if t2_candidates else "18時"

    days = rng.sample(SLOTS["day"], 2)
    places = rng.sample(SLOTS["place"], 2)
    depts = rng.sample(SLOTS["dept"], 2)

    # 2回出現するプレースホルダを個別に差し替える
    out = tpl
    while "{day}" in out:
        out = out.replace("{day}", days.pop(0) if days else rng.choice(SLOTS["day"]), 1)
    while "{place}" in out:
        out = out.replace("{place}", places.pop(0) if places else rng.choice(SLOTS["place"]), 1)
    while "{dept}" in out:
        out = out.replace("{dept}", depts.pop(0) if depts else rng.choice(SLOTS["dept"]), 1)

    return out.format(
        person=rng.choice(SLOTS["person"]),
        thing=rng.choice(SLOTS["thing"]),
        topic=rng.choice(SLOTS["topic"]),
        month=rng.choice(SLOTS["month"]),
        time1=t1,
        time2=t2,
        num=rng.choice(SLOTS["num"]),
        num2=rng.choice(SLOTS["num2"]),
        adj=rng.choice(SLOTS["adj"]),
        timing=rng.choice(SLOTS["timing"]),
    )


def generate_split_spoken(
    split_name: str,
    n_regular: int,
    n_hard_neg: int,
    seed: int,
) -> List[dict]:
    """指定分割専用の合成口語文とハードネガティブ正常文を生成する。"""
    rng = random.Random(seed)
    tpls = TEMPLATES_BY_SPLIT[split_name]
    seen = set()
    rows: List[dict] = []

    def _gen_kind(kind: str, target_n: int) -> None:
        pool = tpls[kind]
        attempts = 0
        count = 0
        max_attempts = target_n * 30
        while count < target_n and attempts < max_attempts:
            attempts += 1
            t_idx = attempts % len(pool)
            text = fill_template(pool[t_idx], rng)
            if text in seen:
                continue
            seen.add(text)
            rows.append(
                {
                    "text": text,
                    "source": "synthetic_spoken",
                    "license": "CC0 / Japan Open Data Lab Original",
                    "doc_id": f"synth_{split_name}_{kind}_{count:05d}",
                    "group_id": f"synth_tpl:{split_name}:{kind}:{t_idx}",
                    "is_hard_negative_candidate": (kind == "hard_negative"),
                    "fixed_split": split_name,
                }
            )
            count += 1

    _gen_kind("regular", n_regular)
    _gen_kind("hard_negative", n_hard_neg)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/synthetic_spoken.jsonl")
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # train 5,400 / dev 750 / sealed 750 の余裕を持ったプールを生成
    all_rows = (
        generate_split_spoken("train", 3600, 1800, args.seed + 101)
        + generate_split_spoken("dev", 500, 250, args.seed + 202)
        + generate_split_spoken("sealed", 500, 250, args.seed + 303)
    )

    with open(out_path, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {}
    for r in all_rows:
        k = f"{r['fixed_split']}_{'hard' if r['is_hard_negative_candidate'] else 'reg'}"
        summary[k] = summary.get(k, 0) + 1
    print(json.dumps({"total": len(all_rows), "breakdown": summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
