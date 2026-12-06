"""外部公開用の書き出し（export-public）。**公開してよい項目だけ**を JSON に出す。

考え方:
- 公開するのは「その日の単勝予測の結果」だけ。DB そのもの・管理画面・JV-Link・モデル・ログは公開しない。
- 公開用データは保存済みの `timepoint_predictions` を**読むだけ**で作る（DB には一切書き込まない）。
- 一般公開の最終予測は**10分前**（自分用の管理UIは5分前が最終だが、一般公開はそれより1段階早い時点にする）。
  10分前が無ければ20分前→30分前へフォールバックする。**5分前の予測は、保存されていても一般公開には使わない。**
- 出す項目は ALLOWED_RACE_KEYS / ALLOWED_HORSE_KEYS に限定し、書き出し前に検査する。
  内部情報（レースID・モデル版・SHA・ファイルパス・DBパス・特徴量・ログ）は**1つも入れない**。
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from keiba_ai.errors import KeibaAIError

# 公開してよい項目（これ以外は出さない）
ALLOWED_TOP_KEYS = ("race_date", "generated_at", "races", "note")
ALLOWED_RACE_KEYS = ("place", "race_number", "post_time", "final_slot", "horses")
# rank = EV_projected 順位（期待値ランキング）。win_probability_rank = AI勝率順位（勝率ランキング）。
# 同じレース・同じ時点snapshotから作った2つの順位で、どちらも公開してよい（本文参照）
ALLOWED_HORSE_KEYS = ("rank", "number", "name", "win_probability", "win_probability_rank", "predicted_final_odds", "expected_value")
SLOT_ORDER = ("10", "20", "30")  # 一般公開で使う時点。発走に近い順。**"5"（5分前）は含めない**
SLOT_LABELS = {"10": "10分前", "20": "20分前", "30": "30分前"}
PUBLIC_NOTE = "AIの予測です。馬券の購入を勧めるものではありません。"
# 公開データに混ざってはいけない語（検査用）
FORBIDDEN_PATTERNS = (
    re.compile(r"[A-Za-z]:\\\\"),          # Windows のファイルパス
    re.compile(r"/home/|/Users/"),          # UNIX のファイルパス
    re.compile(r"\.db\b|\.sqlite"),        # DBファイル
    re.compile(r"[0-9a-f]{40,}"),           # SHA など長い16進
    re.compile(r"(?i)password|token|secret|api[_-]?key|cookie|\.env"),
    re.compile(r"(?i)timepoint-v\d|jv-features|joblib|models[\\/]"),  # モデル・特徴量の内部名
)


def _connect_read_only(db_path: str | Path) -> sqlite3.Connection:
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def _post_time(value: object) -> str:
    """発走時刻を HH:MM にする（保存は ISO 8601 の時刻、または4桁の時刻）。"""
    text = str(value or "").strip()
    if "T" in text and len(text) >= 16:
        return text[11:16]
    digits = text.zfill(4)
    return f"{digits[:2]}:{digits[2:]}" if len(digits) == 4 and digits.isdigit() else ""


def build_public_payload(conn: sqlite3.Connection, race_date: str, *, now: datetime | None = None) -> dict[str, object]:
    """その日の各レースについて、発走に最も近い保存済みの時点（10分前優先。5分前は使わない）の予測を公開用の形にする。

    馬ごとに rank（EV_projected順位＝期待値ランキング）と win_probability_rank（AI勝率順位＝勝率ランキング）を両方入れる。
    どちらも**同じレース・同じ時点snapshotの行**から作るので、片方だけ別の時点が混ざることはない。
    """
    rows = conn.execute(
        """SELECT place_name, race_number, post_time, slot, horse_number, horse_name, win_probability, probability_rank,
                  predicted_final_odds, ev_projected, ev_projected_rank, expected_value, expected_value_rank, race_id
           FROM timepoint_predictions WHERE race_date = ? AND slot != '5'""", (race_date,)).fetchall()
    by_race: dict[str, dict[str, object]] = {}
    for (place, number, post, slot, horse_number, horse_name, probability, probability_rank, final_odds,
         ev_projected, ev_rank, expected_value, expected_rank, race_id) in rows:
        slot = str(slot)
        entry = by_race.get(str(race_id))
        if entry is None or SLOT_ORDER.index(slot) < SLOT_ORDER.index(str(entry["slot"])):
            entry = {"slot": slot, "place": place or "", "race_number": str(number or "").lstrip("0") or str(number or ""),
                     "post_time": _post_time(post), "horses": []}
            by_race[str(race_id)] = entry
        if str(entry["slot"]) != slot:
            continue
        value = ev_projected if ev_projected is not None else expected_value
        rank = ev_rank if ev_rank is not None else expected_rank
        entry["horses"].append({  # type: ignore[union-attr]
            "rank": int(rank) if rank is not None else None,
            "number": str(horse_number).lstrip("0") or str(horse_number),
            "name": horse_name or "",
            "win_probability": round(float(probability) * 100, 1) if probability is not None else None,
            "win_probability_rank": int(probability_rank) if probability_rank is not None else None,
            "predicted_final_odds": round(float(final_odds), 1) if final_odds is not None else None,
            "expected_value": round(float(value), 2) if value is not None else None,
        })
    races = []
    for entry in by_race.values():
        horses = [h for h in entry["horses"]]  # type: ignore[union-attr]
        horses.sort(key=lambda h: (h["rank"] is None, h["rank"] if h["rank"] is not None else 99, -(h["win_probability"] or 0)))
        races.append({"place": entry["place"], "race_number": entry["race_number"], "post_time": entry["post_time"],
                      "final_slot": SLOT_LABELS.get(str(entry["slot"]), ""), "horses": horses})
    races.sort(key=lambda r: (r["post_time"], r["place"], r["race_number"]))
    # 更新時刻は秒まで出す（10分前の予測が反映されたかを見分けられるように）
    payload = {"race_date": race_date, "generated_at": (now or datetime.now().astimezone()).strftime("%Y-%m-%d %H:%M:%S"),
               "note": PUBLIC_NOTE, "races": races}
    assert_public_safe(payload)
    return payload


def assert_public_safe(payload: dict[str, object]) -> None:
    """公開してよい項目だけか、内部情報が混ざっていないかを検査する。"""
    if set(payload) - set(ALLOWED_TOP_KEYS):
        raise KeibaAIError(f"公開データに許可されていない項目があります: {sorted(set(payload) - set(ALLOWED_TOP_KEYS))}")
    for race in payload.get("races", []):  # type: ignore[union-attr]
        if set(race) - set(ALLOWED_RACE_KEYS):
            raise KeibaAIError(f"レースに許可されていない項目があります: {sorted(set(race) - set(ALLOWED_RACE_KEYS))}")
        for horse in race["horses"]:
            if set(horse) - set(ALLOWED_HORSE_KEYS):
                raise KeibaAIError(f"馬に許可されていない項目があります: {sorted(set(horse) - set(ALLOWED_HORSE_KEYS))}")
    text = json.dumps(payload, ensure_ascii=False)
    for pattern in FORBIDDEN_PATTERNS:
        found = pattern.search(text)
        if found:
            raise KeibaAIError("公開データに内部情報らしき文字列が含まれています（書き出しを中止しました）。")


def render_page(template: str, payload: dict[str, object]) -> str:
    """公開ページ（静的HTML）にデータを埋め込む。"""
    marker = "/*__PREDICTIONS__*/null"
    if marker not in template:
        raise KeibaAIError("公開ページのひな形にデータの差し込み位置がありません。")
    return template.replace(marker, json.dumps(payload, ensure_ascii=False))


def export_public(db_path: str | Path, race_date: str, out_dir: str | Path, *, template_path: str | Path | None = None,
                  now: datetime | None = None) -> dict[str, object]:
    """公開用の JSON と HTML を書き出す（DB は読むだけ）。"""
    conn = _connect_read_only(db_path)
    try:
        payload = build_public_payload(conn, race_date, now=now)
    finally:
        conn.close()
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    data_path = directory / "predictions.json"
    data_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    result: dict[str, object] = {"json": str(data_path), "races": len(payload["races"]),  # type: ignore[arg-type]
                                 "horses": sum(len(r["horses"]) for r in payload["races"])}  # type: ignore[union-attr,index]
    template_file = Path(template_path) if template_path else Path("public_site") / "template.html"
    if template_file.is_file():
        page = render_page(template_file.read_text(encoding="utf-8"), payload)
        page_path = directory / "index.html"
        page_path.write_text(page, encoding="utf-8")
        result["html"] = str(page_path)
    return result


def add_public_commands(sub) -> None:  # noqa: ANN001
    parser = sub.add_parser("export-public", help="外部公開用に、その日の単勝予測だけを書き出す（DBは読むだけ）")
    parser.add_argument("--date", required=True, help="開催日 YYYYMMDD")
    parser.add_argument("--out", default=str(Path("public_site") / "build"), help="書き出し先ディレクトリ")
    parser.add_argument("--template", default=str(Path("public_site") / "template.html"))
    parser.set_defaults(func=cmd_export_public)

    parser = sub.add_parser("publish-public", help="公開用データを書き出して Cloudflare Pages へ出す（DBは読むだけ）")
    parser.add_argument("--date", required=True, help="開催日 YYYYMMDD")
    parser.add_argument("--out", default=str(Path("public_site") / "build"), help="公開するディレクトリ")
    parser.add_argument("--template", default=str(Path("public_site") / "template.html"))
    parser.add_argument("--project", default=None,
                        help="Cloudflare Pages のプロジェクト名（既定は環境変数 KEIBA_PUBLIC_PAGES_PROJECT）")
    parser.add_argument("--url", default=None, help="公開URL（更新されたかの確認に使う。既定は環境変数 KEIBA_PUBLIC_PAGES_URL）")
    parser.add_argument("--skip-deploy", action="store_true", help="書き出しと検査だけ行い、Cloudflare へは出さない")
    parser.add_argument("--quiet", action="store_true", help="表示を最小限にする（自動公開から呼ぶとき用）")
    parser.set_defaults(func=cmd_publish_public)


def cmd_publish_public(args) -> int:  # noqa: ANN001
    import os

    from keiba_ai import db
    from keiba_ai.public_publish import DEFAULT_PROJECT_ENV, DEFAULT_URL_ENV, publish

    race_date = args.date if "-" in args.date else f"{args.date[:4]}-{args.date[4:6]}-{args.date[6:]}"
    project = args.project or os.environ.get(DEFAULT_PROJECT_ENV, "")
    if not project and not args.skip_deploy:
        raise KeibaAIError(
            f"Cloudflare Pages のプロジェクト名が分かりません。--project を渡すか、環境変数 {DEFAULT_PROJECT_ENV} を設定してください。")
    result = publish(args.db or db.DEFAULT_DB_PATH, race_date, build_dir=args.out, project=project,
                     template_path=args.template, url=args.url or os.environ.get(DEFAULT_URL_ENV) or None,
                     skip_deploy=args.skip_deploy)
    stamp = f"{datetime.now():%H:%M:%S}"
    timings = result["timings"]  # type: ignore[index]
    print(f"[{stamp}] 公開しました（{race_date}）: {result['races']}レース / {result['horses']}頭"
          f"  書き出し {timings['export']}秒 / 検査 {timings['scan']}秒"
          + (f" / 公開 {timings['deploy']}秒" if "deploy" in timings else "")
          + (f" / 反映確認 {timings['verify']}秒" if "verify" in timings else "")
          + f" / 合計 {timings['total']}秒")
    if not args.quiet:
        print(f"  出したファイル: {', '.join(result['files'])}")  # type: ignore[arg-type]
        print("  検査: 秘密情報・想定外のファイル・書き込み経路は見つかりませんでした")
        if result.get("url"):
            verified = result.get("verify") or {}
            if verified.get("ok"):
                state = f"反映を確認しました（{verified.get('attempts')}回目・{verified.get('seconds')}秒）"
            else:
                # 出すのはステータスコードと短い理由だけ。応答の中身は出さない
                state = f"まだ反映を確認できていません: {verified.get('reason', '理由不明')}"
            print(f"  公開URL: {result['url']}  {state}")
        if not result.get("deployed"):
            print("  （--skip-deploy のため Cloudflare へは出していません）")
    return 0


def cmd_export_public(args) -> int:  # noqa: ANN001
    from keiba_ai import db

    race_date = args.date if "-" in args.date else f"{args.date[:4]}-{args.date[4:6]}-{args.date[6:]}"
    result = export_public(args.db or db.DEFAULT_DB_PATH, race_date, args.out, template_path=args.template)
    print(f"公開用データを書き出しました（{race_date}）: {result['races']}レース / {result['horses']}頭")
    print("  出した項目: 競馬場・レース番号・発走時刻・最終予測時点・馬番・馬名・AI勝率・予測最終オッズ・期待値・順位")
    print("  出していない項目: レースID・モデル名・SHA・ファイルパス・DB・内部ログ・その他の内部情報")
    return 0
