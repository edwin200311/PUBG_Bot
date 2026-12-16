"""프로/상위 랭커 경기 수집."""
from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path

from .db import Store
from .maps import TELEMETRY_TO_KEY
from .pubg_api import PubgApi, match_summary
from .telemetry import extract_samples

log = logging.getLogger("zonebot.collect")

SQUAD_MODES = {"squad", "squad-fpp", "esports-squad-fpp", "esports-squad"}


def ingest_match(api: PubgApi, store: Store, shard: str, match_id: str, source: str,
                 label: str | None = None, require_competitive: bool = False) -> int:
    if store.has_match(match_id):
        return 0
    m = match_summary(api.match(shard, match_id))
    if m["map_name"] not in TELEMETRY_TO_KEY:
        log.debug("랭크 맵 아님: %s %s", match_id, m["map_name"])
        return 0
    if require_competitive and m["match_type"] != "competitive":
        return 0
    if m["game_mode"] and not any(x in m["game_mode"] for x in ("squad",)):
        return 0
    if not m["telemetry_url"]:
        return 0
    events = api.telemetry(m["telemetry_url"], match_id)
    samples = extract_samples(events, match_id, m["team_rank"], m["map_name"])
    store.add_match(m, source, samples, label)
    log.info("저장 %s %s %s 샘플 %d", source, TELEMETRY_TO_KEY[m["map_name"]], match_id, len(samples))
    return len(samples)


def collect_tournaments(api: PubgApi, store: Store, name_filter: str | None = None,
                        limit_tournaments: int = 20, since: str | None = None) -> int:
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
        for mid in ids:
            try:
                total += ingest_match(api, store, "tournament", mid, "tournament", t["id"])
            except Exception as e:  # noqa: BLE001
                log.warning("실패 %s: %s", mid, e)
    return total


def collect_ranked(api: PubgApi, store: Store, region_shard: str = "pc-as", platform: str = "steam",
                   game_mode: str = "squad-fpp", top_n: int = 100) -> int:
    season = api.current_season_id(platform)
    players = api.leaderboard(region_shard, season, game_mode)[:top_n]
    log.info("리더보드 %s %s 상위 %d명", region_shard, game_mode, len(players))
    by_player = api.players_recent_matches(platform, [p["id"] for p in players])
    match_ids = list(dict.fromkeys(mid for ids in by_player.values() for mid in ids))
    total = 0
    for mid in match_ids:
        try:
            total += ingest_match(api, store, platform, mid, "ranked", f"{region_shard}-top{top_n}",
                                  require_competitive=True)
        except Exception as e:  # noqa: BLE001
            log.warning("실패 %s: %s", mid, e)
    return total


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
    return len(samples)
