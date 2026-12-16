"""PUBG 공식 API 클라이언트 (https://documentation.pubg.com).

- 기본 키 호출 제한: 분당 10회 → /matches 와 텔레메트리(CDN)는 제한 없음
- 대회 경기: shard 'tournament'
- 랭크 리더보드: shard 'pc-as', 'pc-kakao', 'pc-eu' ... (지역 샤드)
"""
from __future__ import annotations

import gzip
import json
import os
import time
from collections import deque
from pathlib import Path

import requests

BASE = "https://api.pubg.com"


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.calls: deque[float] = deque()

    def wait(self):
        now = time.monotonic()
        while self.calls and now - self.calls[0] > 60:
            self.calls.popleft()
        if len(self.calls) >= self.per_minute:
            sleep = 60 - (now - self.calls[0]) + 0.5
            time.sleep(max(sleep, 0))
        self.calls.append(time.monotonic())


class PubgApi:
    def __init__(self, api_key: str | None = None, per_minute: int | None = None,
                 cache_dir: str | Path = "data/cache"):
        self.key = api_key or os.environ.get("PUBG_API_KEY")
        if not self.key:
            raise RuntimeError("PUBG_API_KEY 가 설정되지 않았습니다 (.env 확인)")
        self.limiter = RateLimiter(per_minute or int(os.environ.get("PUBG_RPM", "10")))
        self.s = requests.Session()
        self.s.headers.update({
            "Authorization": f"Bearer {self.key}",
            "Accept": "application/vnd.api+json",
            "Accept-Encoding": "gzip",
        })
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)

    # ---------- 저수준 ----------
    def _get(self, path: str, params: dict | None = None, limited: bool = True) -> dict:
        for attempt in range(5):
            if limited:
                self.limiter.wait()
            r = self.s.get(BASE + path, params=params, timeout=30)
            if r.status_code == 429:
                reset = r.headers.get("X-Ratelimit-Reset")
                wait = max(5, int(reset) - int(time.time())) if reset else 30
                time.sleep(min(wait, 70))
                continue
            if r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"요청 실패: {path}")

    # ---------- 대회 ----------
    def tournaments(self) -> list[dict]:
        return self._get("/tournaments")["data"]

    def tournament_match_ids(self, tournament_id: str) -> list[str]:
        d = self._get(f"/tournaments/{tournament_id}")
        return [i["id"] for i in d.get("included", []) if i.get("type") == "match"]

    # ---------- 랭크 ----------
    def seasons(self, shard: str = "steam") -> list[dict]:
        return self._get(f"/shards/{shard}/seasons")["data"]

    def current_season_id(self, shard: str = "steam") -> str:
        for s in self.seasons(shard):
            if s["attributes"].get("isCurrentSeason"):
                return s["id"]
        raise RuntimeError("현재 시즌을 찾지 못했습니다")

    def leaderboard(self, region_shard: str, season_id: str, game_mode: str = "squad-fpp") -> list[dict]:
        d = self._get(f"/shards/{region_shard}/leaderboards/{season_id}/{game_mode}")
        players = [i for i in d.get("included", []) if i.get("type") == "player"]
        players.sort(key=lambda p: p["attributes"].get("rank", 9999))
        return players

    def players_recent_matches(self, platform: str, player_ids: list[str]) -> dict[str, list[str]]:
        """최대 10명씩. 최근 14일 경기 ID 반환."""
        out: dict[str, list[str]] = {}
        for i in range(0, len(player_ids), 10):
            chunk = player_ids[i:i + 10]
            d = self._get(f"/shards/{platform}/players", {"filter[playerIds]": ",".join(chunk)})
            for p in d["data"]:
                out[p["id"]] = [m["id"] for m in p["relationships"]["matches"]["data"]]
        return out

    # ---------- 경기 ----------
    def match(self, shard: str, match_id: str) -> dict:
        cp = self.cache / f"match_{shard}_{match_id}.json"
        if cp.exists():
            return json.loads(cp.read_text())
        d = self._get(f"/shards/{shard}/matches/{match_id}", limited=False)
        if os.environ.get("ZB_KEEP_TELEMETRY", "0") == "1":
            cp.write_text(json.dumps(d))
        return d

    def telemetry(self, url: str, match_id: str) -> list[dict]:
        cp = self.cache / f"tel_{match_id}.json.gz"
        if cp.exists():
            with gzip.open(cp, "rt", encoding="utf-8") as f:
                return json.load(f)
        r = requests.get(url, headers={"Accept-Encoding": "gzip"}, timeout=120)
        r.raise_for_status()
        data = r.json()
        # 원본 텔레메트리는 한 판에 수 MB → 기본은 저장하지 않음 (필요한 위치 정보만 DB에 저장됨)
        if os.environ.get("ZB_KEEP_TELEMETRY", "0") == "1":
            with gzip.open(cp, "wt", encoding="utf-8") as f:
                json.dump(data, f)
        return data


def match_summary(match: dict) -> dict:
    """경기 JSON → 맵/모드/텔레메트리 URL/팀 순위."""
    a = match["data"]["attributes"]
    inc = match.get("included", [])
    tel_url = next((i["attributes"]["URL"] for i in inc if i["type"] == "asset"), None)
    team_rank = {}
    for i in inc:
        if i["type"] == "roster":
            st = i["attributes"]["stats"]
            team_rank[int(st["teamId"])] = int(st["rank"])
    return {
        "id": match["data"]["id"],
        "map_name": a.get("mapName"),
        "game_mode": a.get("gameMode"),
        "match_type": a.get("matchType"),
        "created_at": a.get("createdAt"),
        "telemetry_url": tel_url,
        "team_rank": team_rank,
    }
