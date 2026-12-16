"""텔레메트리 → '자기장 단계별 팀 위치' 샘플 추출.

자기장 단계 k:
  - 흰 원(W_k)이 처음 나타난 순간부터 다음 흰 원이 나타날 때까지
  - 스냅샷 시점 = 파란 자기장이 W_k 크기까지 줄어든 순간 (= 그 단계의 '최종 자리')
각 팀에 대해 스냅샷 시점의 생존 팀원 평균 위치를 '팀 자리'로 기록한다.
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime

from .maps import TELEMETRY_TO_KEY


def _ts(s: str) -> float:
    # '2024-05-01T12:34:56.789Z'
    s = s.rstrip("Z")
    if "." in s:
        head, frac = s.split(".")
        s = f"{head}.{frac[:6]}"
    return datetime.fromisoformat(s).timestamp()


@dataclass
class ZonePhase:
    phase: int
    wx: float
    wy: float
    wr: float           # 흰 원 (다음 자기장)
    bx: float
    by: float
    br: float           # 흰 원이 나타났을 때의 파란 원
    t_start: float      # 흰 원 등장
    t_close: float      # 파란 원이 흰 원까지 줄어든 시점
    t_end: float        # 다음 흰 원 등장 (또는 경기 종료)


@dataclass
class TeamSample:
    match_id: str
    map_key: str
    phase: int
    wx: float
    wy: float
    wr: float
    bx: float
    by: float
    br: float
    team_id: int
    x: float
    y: float
    spread: float
    n_alive: int
    rank: int | None
    survived_next: int  # 다음 단계 종료 시점까지 생존 여부 (1/0)
    alive_teams: int

    def as_row(self) -> dict:
        return asdict(self)


def _same_circle(a, b, tol=100.0) -> bool:
    return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol and abs(a[2] - b[2]) < tol


def extract_phases(events: list[dict]) -> list[ZonePhase]:
    states = [e for e in events if e.get("_T") == "LogGameStatePeriodic"]
    phases: list[ZonePhase] = []
    cur = None
    for e in states:
        g = e["gameState"]
        t = _ts(e["_D"])
        wr = g.get("poisonGasWarningRadius") or 0
        if wr <= 0:
            continue
        wp = g.get("poisonGasWarningPosition") or {}
        sp = g.get("safetyZonePosition") or {}
        w = (wp.get("x", 0), wp.get("y", 0), wr)
        if cur is None or not _same_circle(w, (cur.wx, cur.wy, cur.wr)):
            if cur is not None:
                cur.t_end = t
                if cur.t_close is None:
                    cur.t_close = t
            cur = ZonePhase(len(phases) + 1, w[0], w[1], w[2],
                            sp.get("x", 0), sp.get("y", 0), g.get("safetyZoneRadius") or 0,
                            t, None, None)
            phases.append(cur)
        sr = g.get("safetyZoneRadius") or 0
        if cur.t_close is None and sr > 0 and sr <= cur.wr * 1.02:
            cur.t_close = t
        cur.t_end = t
    for p in phases:
        if p.t_close is None:
            p.t_close = p.t_end
    return phases


def extract_samples(events: list[dict], match_id: str, team_rank: dict[int, int] | None = None,
                    map_name: str | None = None) -> list[TeamSample]:
    team_rank = dict(team_rank or {})
    if map_name is None:
        ms = next((e for e in events if e.get("_T") == "LogMatchStart"), None)
        map_name = ms.get("mapName") if ms else None
    map_key = TELEMETRY_TO_KEY.get(map_name or "")
    if map_key is None:
        return []

    # 위치 기록
    pos: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    team_of: dict[str, int] = {}
    death: dict[str, float] = {}
    for e in events:
        T = e.get("_T")
        if T == "LogPlayerPosition":
            c = e.get("character") or {}
            aid = c.get("accountId")
            loc = c.get("location") or {}
            if not aid or c.get("teamId") is None:
                continue
            team_of[aid] = int(c["teamId"])
            pos[aid].append((_ts(e["_D"]), loc.get("x", 0), loc.get("y", 0)))
        elif T in ("LogPlayerKillV2", "LogPlayerKill"):
            v = e.get("victim") or {}
            aid = v.get("accountId")
            if aid:
                t = _ts(e["_D"])
                death[aid] = max(death.get(aid, 0), t)
                if v.get("teamId") is not None:
                    team_of.setdefault(aid, int(v["teamId"]))
        elif T == "LogMatchEnd" and not team_rank:
            for cw in e.get("characters") or []:
                c = cw.get("character", cw)
                if c.get("teamId") is not None and c.get("ranking"):
                    team_rank[int(c["teamId"])] = int(c["ranking"])
    for aid in pos:
        pos[aid].sort()
    times = {aid: [p[0] for p in v] for aid, v in pos.items()}

    members: dict[int, list[str]] = defaultdict(list)
    for aid, tid in team_of.items():
        members[tid].append(aid)

    def elim_time(tid: int) -> float:
        ts = [death.get(a, math.inf) for a in members[tid]]
        return max(ts) if ts else math.inf

    def where(aid: str, t: float):
        ts = times.get(aid)
        if not ts:
            return None
        i = bisect.bisect_right(ts, t + 5) - 1
        if i < 0 or ts[i] < t - 40:
            return None
        return pos[aid][i][1:]

    phases = extract_phases(events)
    out: list[TeamSample] = []
    for k, ph in enumerate(phases):
        t = ph.t_close
        nxt = phases[k + 1].t_close if k + 1 < len(phases) else ph.t_end + 1e9
        alive_teams = [tid for tid in members if elim_time(tid) > t]
        for tid in alive_teams:
            pts = []
            for aid in members[tid]:
                if death.get(aid, math.inf) <= t:
                    continue
                p = where(aid, t)
                if p:
                    pts.append(p)
            if not pts:
                continue
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            spread = max(math.hypot(p[0] - cx, p[1] - cy) for p in pts)
            out.append(TeamSample(
                match_id, map_key, ph.phase, ph.wx, ph.wy, ph.wr, ph.bx, ph.by, ph.br,
                tid, cx, cy, spread, len(pts), team_rank.get(tid),
                int(elim_time(tid) > nxt), len(alive_teams)))
    return out
