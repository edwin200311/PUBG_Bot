"""프로/상위 랭커 경기 수집."""
from __future__ import annotations

import gzip
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .db import Store
from .maps import TELEMETRY_TO_KEY
from .pubg_api import PubgApi, match_summary
from .telemetry import extract_samples
from . import terrain

log = logging.getLogger("zonebot.collect")

SQUAD_MODES = {"squad", "squad-fpp", "esports-squad-fpp", "esports-squad"}
DEFAULT_WORKERS = int(os.environ.get("ZB_WORKERS", 4))


# ------------------------------------------------------------------ 작업 프로세스
# 경기 정보·텔레메트리는 호출 제한이 없으므로 여러 프로세스에서 동시에 받고 분석한다.
# (JSON 분석이 CPU 작업이라 스레드보다 프로세스가 빠름) DB 저장은 메인 프로세스만 한다.
_worker_api = None


def _init_worker(api_factory, log_level):
    global _worker_api
    logging.basicConfig(level=log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _worker_api = api_factory()


def _fetch_one(shard: str, match_id: str, require_competitive: bool):
    """→ (상태, 경기요약, 샘플목록, 사유)  상태: ok / skip / error"""
    api = _worker_api
    try:
        m = match_summary(api.match(shard, match_id))
        if m["map_name"] not in TELEMETRY_TO_KEY:
            return "skip", m, [], f"랭크 맵 아님({m['map_name']})"
        if require_competitive and m["match_type"] != "competitive":
            return "skip", m, [], f"경쟁전 아님({m['match_type']})"
        if m["game_mode"] and "squad" not in m["game_mode"]:
            return "skip", m, [], f"스쿼드 아님({m['game_mode']})"
        if not m["telemetry_url"]:
            return "skip", m, [], "텔레메트리 없음"
        events = api.telemetry(m["telemetry_url"], match_id)
        samples = extract_samples(events, match_id, m["team_rank"], m["map_name"])
        key = TELEMETRY_TO_KEY[m["map_name"]]
        m["_heights"] = (key,) + terrain.heights_from_events(events, key)   # 지형 높이 (능선·단차 판별용)
        del events
        return "ok", m, samples, ""
    except Exception as e:  # noqa: BLE001
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code == 404:   # 보관 기간(약 14일)이 지난 경기 → 다시 시도하지 않음
            return "skip", {"id": match_id}, [], "경기 기록 없음(404, 보관 기간 지남)"
        return "error", {"id": match_id}, [], f"{type(e).__name__}: {e}"


class _ApiFactory:
    """작업 프로세스에서 PubgApi 를 새로 만든다 (피클 가능)."""
    def __init__(self, api_key, cache_dir):
        self.api_key, self.cache_dir = api_key, cache_dir

    def __call__(self):
        return PubgApi(self.api_key, cache_dir=self.cache_dir)


def ingest_many(api, store: Store, shard: str, match_ids: list[str], source: str,
                label: str | None = None, require_competitive: bool = False,
                workers: int | None = None, api_factory=None) -> int:
    """경기 여러 개를 동시에 받아 저장. 반환: 새로 저장한 샘플 수."""
    todo = [m for m in dict.fromkeys(match_ids) if not store.has_match(m) and not store.is_skipped(m)]
    if not todo:
        log.info("새 경기 없음 (%d개 모두 처리됨)", len(match_ids))
        return 0
    workers = max(1, workers or DEFAULT_WORKERS)
    log.info("경기 %d개 처리 시작 (동시 %d개)", len(todo), workers)
    stats = {"ok": 0, "skip": 0, "error": 0}
    total = 0
    t0 = time.time()
    heights = terrain.HeightStore()

    def handle(i, res):
        nonlocal total
        status, m, samples, reason = res
        stats[status] += 1
        h = m.pop("_heights", None)
        if h is not None:
            heights.add(*h)
            heights.mark_done(m["id"])
        if status == "ok":
            store.add_match(m, source, samples, label)
            total += len(samples)
            log.info("[%d/%d] 저장 %s %s 샘플 %d", i, len(todo), TELEMETRY_TO_KEY.get(m["map_name"]),
                     m["id"], len(samples))
        elif status == "skip":
            store.mark_skipped(m["id"], reason)
            log.debug("[%d/%d] 건너뜀 %s: %s", i, len(todo), m["id"], reason)
        else:
            log.warning("[%d/%d] 실패 %s: %s", i, len(todo), m["id"], reason)
        if i % 25 == 0 or i == len(todo):
            heights.save()
            el = time.time() - t0
            log.info("진행 %d/%d · 저장 %d · 건너뜀 %d · 실패 %d · %.0f초 경과, 남은 예상 %.0f분",
                     i, len(todo), stats["ok"], stats["skip"], stats["error"], el,
                     el / i * (len(todo) - i) / 60)

    if workers == 1:
        global _worker_api
        _worker_api = api
        for i, mid in enumerate(todo, 1):
            handle(i, _fetch_one(shard, mid, require_competitive))
    else:
        factory = api_factory or _ApiFactory(api.key, str(api.cache))
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(factory, logging.getLogger().level)) as ex:
            futs = [ex.submit(_fetch_one, shard, mid, require_competitive) for mid in todo]
            for i, f in enumerate(as_completed(futs), 1):
                handle(i, f.result())
    log.info("완료: 저장 %d경기(샘플 %d) · 건너뜀 %d · 실패 %d · %.1f분",
             stats["ok"], total, stats["skip"], stats["error"], (time.time() - t0) / 60)
    return total


def _fetch_heights(shard: str, match_id: str):
    """이미 저장된 경기의 텔레메트리를 다시 받아 높이만 뽑는다 (샘플은 그대로)."""
    api = _worker_api
    try:
        m = match_summary(api.match(shard, match_id))
        key = TELEMETRY_TO_KEY.get(m["map_name"])
        if key is None or not m["telemetry_url"]:
            return match_id, None, "랭크 맵 아님 / 텔레메트리 없음"
        events = api.telemetry(m["telemetry_url"], match_id)
        return match_id, (key,) + terrain.heights_from_events(events, key), ""
    except Exception as e:  # noqa: BLE001
        return match_id, None, f"{type(e).__name__}: {e}"


def backfill_terrain(api, store: Store, workers: int | None = None, days: int = 14) -> int:
    """DB 에 있는 최근 경기(텔레메트리 보관 기간 약 14일)의 높이를 채운다. 반환: 처리한 경기 수."""
    heights = terrain.HeightStore()
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - days * 86400))
    rows = store.conn.execute("SELECT id, source FROM matches WHERE created_at >= ? ORDER BY created_at DESC",
                              (since,)).fetchall()
    todo = [(("tournament" if r["source"] == "tournament" else "steam"), r["id"]) for r in rows
            if not heights.is_done(r["id"])]
    log.info("높이 채우기: 최근 %d일 경기 %d개 중 %d개", days, len(rows), len(todo))
    if not todo:
        return 0
    workers = max(1, workers or DEFAULT_WORKERS)
    ok = 0
    t0 = time.time()

    def handle(i, res):
        nonlocal ok
        mid, h, why = res
        if h is not None:
            heights.add(*h)
            heights.mark_done(mid)
            ok += 1
        else:
            log.debug("높이 건너뜀 %s: %s", mid, why)
        if i % 25 == 0 or i == len(todo):
            heights.save()
            el = time.time() - t0
            log.info("높이 %d/%d · 성공 %d · %.0f초 경과, 남은 예상 %.0f분", i, len(todo), ok, el,
                     el / i * (len(todo) - i) / 60)

    if workers == 1:
        global _worker_api
        _worker_api = api
        for i, (sh, mid) in enumerate(todo, 1):
            handle(i, _fetch_heights(sh, mid))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(_ApiFactory(api.key, str(api.cache)), logging.getLogger().level)) as ex:
            futs = [ex.submit(_fetch_heights, sh, mid) for sh, mid in todo]
            for i, f in enumerate(as_completed(futs), 1):
                handle(i, f.result())
    heights.save()
    for k in maps_keys():
        log.info("지형 높이 %s: 지도의 %.1f%% 칸 채움", k, heights.coverage(k) * 100)
    return ok


def maps_keys():
    from .maps import MAPS
    return list(MAPS)


def ingest_match(api: PubgApi, store: Store, shard: str, match_id: str, source: str,
                 label: str | None = None, require_competitive: bool = False) -> int:
    return ingest_many(api, store, shard, [match_id], source, label, require_competitive, workers=1)


def collect_tournaments(api: PubgApi, store: Store, name_filter: str | None = None,
                        limit_tournaments: int = 20, since: str | None = None,
                        workers: int | None = None) -> int:
    ts = api.tournaments()
    ts.sort(key=lambda t: t["attributes"].get("createdAt", ""), reverse=True)
    if since:
        ts = [t for t in ts if t["attributes"].get("createdAt", "") >= since]
    if name_filter:
        ts = [t for t in ts if name_filter.lower() in t["id"].lower()]
    total = 0
    for t in ts[:limit_tournaments]:
        ids = api.tournament_match_ids(t["id"])
        log.info("대회 %s: 경기 %d", t["id"], len(ids))
        total += ingest_many(api, store, "tournament", ids, "tournament", t["id"], workers=workers)
    return total


def collect_ranked(api: PubgApi, store: Store, region_shard: str = "pc-as", platform: str = "steam",
                   game_mode: str = "squad-fpp", top_n: int = 100, workers: int | None = None) -> int:
    season = api.current_season_id(platform)
    players = api.leaderboard(region_shard, season, game_mode)[:top_n]
    log.info("리더보드 %s %s 상위 %d명", region_shard, game_mode, len(players))
    by_player = api.players_recent_matches(platform, [p["id"] for p in players])
    match_ids = list(dict.fromkeys(mid for ids in by_player.values() for mid in ids))
    return ingest_many(api, store, platform, match_ids, "ranked", f"{region_shard}-top{top_n}",
                       require_competitive=True, workers=workers)


def import_file(store: Store, telemetry_path: str, match_json: str | None = None,
                source: str = "manual", label: str | None = None) -> int:
    """API 없이 텔레메트리 파일(.json / .json.gz)을 직접 넣기."""
    p = Path(telemetry_path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        events = json.load(f)
    if match_json:
        summary = match_summary(json.loads(Path(match_json).read_text()))
    else:
        mid = p.name.split(".")[0]
        summary = {"id": mid, "team_rank": {}}
    samples = extract_samples(events, summary["id"], summary.get("team_rank"), summary.get("map_name"))
    store.add_match(summary, source, samples, label)
    key = samples[0].map_key if samples else TELEMETRY_TO_KEY.get(summary.get("map_name") or "")
    if key:
        hs = terrain.HeightStore()
        hs.add(key, *terrain.heights_from_events(events, key))
        hs.mark_done(summary["id"])
        hs.save()
    return len(samples)
