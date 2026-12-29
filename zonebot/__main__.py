"""명령줄 도구.

python -m zonebot collect-tournaments [--filter pgc] [--limit 20] [--since 2025-01-01]
python -m zonebot collect-ranked [--region pc-as] [--mode squad-fpp] [--top 100]
python -m zonebot import 텔레메트리.json(.gz) [--match 경기.json]
python -m zonebot analyze 스크린샷.png [--map 에란겔] [--out 결과.png]
python -m zonebot name-spot 에란겔 3950 4500 "포친키 교회" [--radius 60]
python -m zonebot hot-spots 에란겔 [--phase 5] [--top 30]
python -m zonebot secret 스크린샷.png [--color 1] [--map 에란겔]   (또는 secret --map 에란겔: 전체 목록)
python -m zonebot stats
python -m zonebot bot
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from dotenv import load_dotenv


def main(argv=None):
    load_dotenv()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="zonebot")
    p.add_argument("--db", default=os.environ.get("ZB_DB", "data/zonebot.db"))
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("collect-tournaments", help="공식 대회 경기 수집")
    a.add_argument("--filter"); a.add_argument("--limit", type=int, default=20); a.add_argument("--since")
    a.add_argument("--workers", type=int, help="동시에 처리할 경기 수 (기본 4)")

    a = sub.add_parser("collect-ranked", help="랭크 상위권 경기 수집")
    a.add_argument("--region", default="pc-as"); a.add_argument("--platform", default="steam")
    a.add_argument("--mode", default="squad-fpp"); a.add_argument("--top", type=int, default=100)
    a.add_argument("--workers", type=int, help="동시에 처리할 경기 수 (기본 4)")

    a = sub.add_parser("import", help="텔레메트리 파일 직접 넣기")
    a.add_argument("telemetry"); a.add_argument("--match"); a.add_argument("--source", default="manual")

    a = sub.add_parser("analyze", help="스크린샷 분석")
    a.add_argument("image"); a.add_argument("--map"); a.add_argument("--out", default="result.jpg")
    a.add_argument("--color", help="내 팀 번호(1~4) 또는 색"); a.add_argument("--no-spots", action="store_true")

    a = sub.add_parser("name-spot", help="자리 이름 등록 (좌표 m)")
    a.add_argument("map"); a.add_argument("x", type=float); a.add_argument("y", type=float)
    a.add_argument("name"); a.add_argument("--radius", type=float, default=60)

    a = sub.add_parser("hot-spots", help="이름 붙일 후보: 맵 전체에서 많이 쓰인 자리")
    a.add_argument("map"); a.add_argument("--phase", type=int); a.add_argument("--top", type=int, default=30)

    a = sub.add_parser("secret", help="가장 가까운 비밀의 방")
    a.add_argument("image", nargs="?"); a.add_argument("--map"); a.add_argument("--color")
    a.add_argument("--out", default="secret.jpg")

    a = sub.add_parser("terrain", help="이미 수집한 최근 경기(약 14일)에서 지형 높이 채우기 (능선·단차 판별용)")
    a.add_argument("--days", type=int, default=14); a.add_argument("--workers", type=int)

    a = sub.add_parser("terrain-examples", help="집보다 지형(능선·단차)을 추천하는 흰 원 예시 찾기")
    a.add_argument("--map"); a.add_argument("--top", type=int, default=3)
    a.add_argument("--out", default="data/examples"); a.add_argument("--per-phase", type=int, default=40)

    sub.add_parser("stats", help="수집 현황")
    sub.add_parser("clean-empty", help="위치 기록 0개인 경기를 지워 다음 수집 때 다시 받기")
    sub.add_parser("bot", help="디스코드 봇 실행")
    args = p.parse_args(argv)

    from . import maps
    from .db import Store

    if args.cmd == "bot":
        os.environ["ZB_DB"] = args.db
        from .bot import run
        run()
        return

    store = Store(args.db)

    if args.cmd in ("collect-tournaments", "collect-ranked"):
        from .collect import collect_ranked, collect_tournaments
        from .pubg_api import PubgApi
        api = PubgApi()
        if args.cmd == "collect-tournaments":
            n = collect_tournaments(api, store, args.filter, args.limit, args.since, args.workers)
        else:
            n = collect_ranked(api, store, args.region, args.platform, args.mode, args.top, args.workers)
        print(f"새 샘플 {n}개 저장")

    elif args.cmd == "terrain":
        from .collect import backfill_terrain
        from .pubg_api import PubgApi
        print(f"높이 채운 경기 {backfill_terrain(PubgApi(), store, args.workers, args.days)}개")

    elif args.cmd == "terrain-examples":
        from .examples import run as run_examples
        mm = maps.resolve(args.map) if args.map else None
        print(run_examples(store, mm.key if mm else None, args.top, args.out, args.per_phase))

    elif args.cmd == "import":
        from .collect import import_file
        print(f"샘플 {import_file(store, args.telemetry, args.match, args.source)}개 저장")

    elif args.cmd == "analyze":
        from .service import analyze
        with open(args.image, "rb") as f:
            res = analyze(f.read(), store, args.map, args.color, not args.no_spots)
        print(res.text)
        if res.image_png:
            with open(args.out, "wb") as f:
                f.write(res.image_png)
            print(f"→ {args.out}")

    elif args.cmd == "secret":
        from .service import analyze, secret_overview
        if args.image:
            with open(args.image, "rb") as f:
                res = analyze(f.read(), store, args.map, args.color, False, want_secret=True)
        else:
            m = maps.resolve(args.map) or sys.exit("--map 으로 맵을 고르거나 스크린샷을 주세요")
            res = secret_overview(m.key)
        print(res.text)
        if res.image_png:
            with open(args.out, "wb") as f:
                f.write(res.image_png)
            print(f"→ {args.out}")

    elif args.cmd == "name-spot":
        m = maps.resolve(args.map) or sys.exit("맵 이름 오류")
        store.add_spot_name(m.key, args.x * 100, args.y * 100, args.name, args.radius * 100)
        print("등록 완료")

    elif args.cmd == "hot-spots":
        import numpy as np
        from .cluster import dbscan
        m = maps.resolve(args.map) or sys.exit("맵 이름 오류")
        rows = store.samples(m.key, args.phase)
        if not rows:
            sys.exit("데이터 없음")
        xy = np.array([(r["x"], r["y"]) for r in rows])
        lab = dbscan(xy, 5000, 5)
        out = []
        for l in set(lab) - {-1}:
            pts = xy[lab == l]
            out.append((len(pts), pts.mean(0)))
        out.sort(key=lambda t: -t[0])
        named = store.spot_names(m.key)
        for n, (x, y) in out[:args.top]:
            nm = next((s["name"] for s in named if np.hypot(s["x"] - x, s["y"] - y) <= s["radius"]), "")
            print(f"{n:5d}팀  x={x / 100:7.0f}m  y={y / 100:7.0f}m  {nm}")

    elif args.cmd == "clean-empty":
        print(f"{store.delete_empty_matches()}경기 삭제 (다음 수집 때 다시 받음)")

    elif args.cmd == "stats":
        rows = store.stats()
        if not rows:
            print("데이터 없음")
        for r in rows:
            name = maps.MAPS[r["map_key"]].ko if r["map_key"] in maps.MAPS else "맵 미상"
            empty = f"  (위치 기록 0개인 경기 {r['empty']})" if r["empty"] else ""
            print(f"{name:6s} {r['source']:10s} {r['matches']:6,d}경기 {r['samples']:8,d}샘플{empty}")
        from . import terrain
        hs = terrain.HeightStore()
        for k, m in maps.MAPS.items():
            if (terrain.TERRAIN_DIR / f"{k}.npz").exists():
                print(f"지형 높이 {m.ko}: 지도의 {hs.coverage(k) * 100:.1f}% 칸 채움")


if __name__ == "__main__":
    main()
