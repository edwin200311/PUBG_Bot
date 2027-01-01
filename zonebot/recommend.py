"""비슷한 자기장의 과거 프로 경기 → 꿀자리 1~3순위."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

from . import terrain
from .cluster import dbscan
from .db import Store

SOURCE_WEIGHT = {
    "tournament": float(os.environ.get("ZB_W_TOURNAMENT", 1.0)),
    "ranked": float(os.environ.get("ZB_W_RANKED", 0.5)),
    "manual": 1.0,
}
MIN_SAMPLES = int(os.environ.get("ZB_MIN_SAMPLES", 12))


@dataclass
class Spot:
    rank: int
    x: float
    y: float
    name: str
    score: float
    usage: float            # 비슷한 자기장에서 이 자리를 잡은 비율
    top5_rate: float        # 이 자리 팀의 TOP5 비율
    survive_rate: float     # 다음 자기장까지 생존 비율
    n_teams: int
    n_matches: int
    dist_from_center_m: float
    detour_m: float | None = None
    kind: str = ""          # building / ridge / step / open / terrain (terrain.py)
    kind_note: str = ""     # 예: '주변보다 9m 높음'


@dataclass
class Recommendation:
    map_key: str
    phase_guess: int | None
    spots: list[Spot] = field(default_factory=list)
    n_similar_samples: int = 0
    n_similar_matches: int = 0
    message: str = ""


DIRS = ["동", "남동", "남", "남서", "서", "북서", "북", "북동"]


def direction_ko(dx: float, dy: float) -> str:
    # 텔레메트리 y는 아래쪽(남쪽)이 + 방향
    a = math.degrees(math.atan2(dy, dx)) % 360
    return DIRS[int(((a + 22.5) % 360) // 45)]


def _label(store: Store, map_key: str, x: float, y: float, wx: float, wy: float) -> str:
    best, bd = None, 1e18
    for s in store.spot_names(map_key):
        d = math.hypot(s["x"] - x, s["y"] - y)
        if d <= s["radius"] and d < bd:
            best, bd = s["name"], d
    if best:
        return best
    d = math.hypot(x - wx, y - wy) / 100
    if d < 60:
        return "흰 원 정중앙"
    return f"흰 원 중심 기준 {direction_ko(x - wx, y - wy)}쪽 {d:,.0f}m"


def guess_phase(store: Store, map_key: str, r: float) -> int | None:
    radii = store.phase_radii(map_key)
    if not radii:
        return None
    return min(radii, key=lambda p: abs(math.log(radii[p] / r)))


def recommend(store: Store, map_key: str, wx: float, wy: float, wr: float,
              me: tuple[float, float] | None = None, top: int = 3) -> Recommendation:
    phase = guess_phase(store, map_key, wr)
    rec = Recommendation(map_key, phase)
    # 가중치가 0.05 를 넘을 수 있는 표본만 DB 에서 바로 골라 온다 (전체를 읽지 않아 빠름, 결과는 같음)
    rows = store.near_samples(map_key, wx, wy, wr)
    if not rows:
        rec.message = ("이 맵의 수집 데이터가 아직 없습니다." if not store.has_samples(map_key) else
                       "비슷한 자기장 데이터가 부족합니다 (0개). 경기 데이터를 더 수집해 주세요.")
        return rec
    a = np.array([r[:7] + (SOURCE_WEIGHT.get(r[7], 0.5), r[8]) for r in rows], float)
    mids = np.array([r[9] for r in rows])
    d = np.hypot(a[:, 0] - wx, a[:, 1] - wy) / wr
    lr = np.log(a[:, 2] / wr)
    w = np.exp(-0.5 * (d / 0.3) ** 2) * np.exp(-0.5 * (lr / 0.2) ** 2) * a[:, 7]
    w *= np.where(a[:, 8] > 15000, 0.5, 1.0)                       # 흩어진 팀은 절반 가중치
    inside = np.hypot(a[:, 3] - wx, a[:, 4] - wy) <= wr * 1.02     # 이번 흰 원 안의 자리만
    keep = (w > 0.05) & inside
    if keep.sum() < MIN_SAMPLES:
        rec.n_similar_samples = int(keep.sum())
        rec.message = (f"비슷한 자기장 데이터가 부족합니다 ({int(keep.sum())}개). "
                       "경기 데이터를 더 수집해 주세요.")
        return rec

    a, w, mids = a[keep], w[keep], mids[keep]
    rec.n_similar_samples = len(a)
    rec.n_similar_matches = len(set(mids))
    rank = a[:, 5]
    rank_score = np.where(rank > 0, np.clip(1 - (rank - 1) / 12, 0, 1), 0.3)
    q = 0.6 * rank_score + 0.4 * a[:, 6]

    eps = float(np.clip(wr * 0.06, 3500, 9000))                    # 35~90m
    total_w = w.sum()
    nb = terrain.near_building(map_key, a[:, 3], a[:, 4])           # 팀 위치마다 건물 옆인지
    thr = max(total_w * 0.02, 1.0)
    # TOP 3 는 종류(건물·능선·단차) 구분 없이 같은 점수식으로만 뽑는다 — 지형 자리는 실제로 더 많이 쓰이고
    # 성과가 좋을 때만 위로 올라온다. 종류는 결과에 이름표로만 붙는다.
    # (TERRAIN_SPLIT=1: 건물·지형을 각자 다른 반경으로 묶는 실험 방식. 이후 경기로 검증해 보니 예측이 나아지지 않아 기본은 끔)
    if TERRAIN_SPLIT and nb.any() and (~nb).any():
        cands = []
        for sel, e in ((nb, eps), (~nb, eps * TERRAIN_EPS)):
            cands += _clusters(a[sel], w[sel], q[sel], rank[sel], mids[sel], e, thr, total_w, wx, wy, wr, nb[sel])
    else:
        cands = _clusters(a, w, q, rank, mids, eps, thr, total_w, wx, wy, wr, nb)
    _score(cands, wr, me)
    if not cands:
        rec.message = "뚜렷하게 몰리는 자리가 없습니다 (데이터 부족 또는 자리가 흩어짐)."
        return rec

    def make(i, c):
        # 자리 중심 한 점이 아니라, 이 자리에 있던 팀 위치의 절반 이상이 건물 옆이면 건물 자리
        # (큰 마을은 중심이 길 한가운데로 잡혀도 건물 자리)
        kind, note = terrain.classify(map_key, c["x"], c["y"], building=c["bfrac"] >= 0.5)
        return Spot(i, c["x"], c["y"], _label(store, map_key, c["x"], c["y"], wx, wy),
                    round(c["score"], 3), round(c["usage"], 3), round(c["top5"], 3), round(c["surv"], 3),
                    c["n"], c["nm"], round(c["dc"] / 100), round(c["detour"] / 100) if "detour" in c else None,
                    kind, note)

    for i, c in enumerate(cands[:top], 1):
        rec.spots.append(make(i, c))

    return rec


TERRAIN_SPLIT = os.environ.get("ZB_TERRAIN_SPLIT", "0") == "1"   # 건물·지형을 따로 묶기 (실험용, 기본 끔: 지난 경기로 검증했을 때 예측이 나아지지 않음)
TERRAIN_EPS = float(os.environ.get("ZB_TERRAIN_EPS", 1.6))       # 지형 자리 묶는 반경 = 건물 반경 × 이 값


def _clusters(a, w, q, rank, mids, eps, thr, total_w, wx, wy, wr, nb):
    """팀 위치 → 자리 덩어리 후보 (점수는 _score 에서)."""
    labels = dbscan(a[:, 3:5], eps, thr, w)
    cands = []
    for lab in set(labels) - {-1}:
        m = labels == lab
        ww = w[m]
        cx = float(np.average(a[m, 3], weights=ww))
        cy = float(np.average(a[m, 4], weights=ww))
        usage = ww.sum() / total_w
        prior, k = 0.45, 2.0                                       # 표본 적을 때 평균으로 당김
        quality = (np.sum(ww * q[m]) + prior * k) / (ww.sum() + k)
        top5 = float(np.sum(ww * ((rank[m] > 0) & (rank[m] <= 5))) / ww.sum())
        surv = float(np.sum(ww * a[m, 6]) / ww.sum())
        dc = math.hypot(cx - wx, cy - wy)
        cands.append(dict(x=cx, y=cy, usage=usage, quality=quality, top5=top5, surv=surv,
                          n=int(m.sum()), nm=len(set(mids[m])), dc=dc,
                          bfrac=float(np.sum(ww * nb[m]) / ww.sum())))
    return cands


def _score(cands, wr, me):
    """모든 후보를 같은 기준으로 점수 매기고 정렬 (건물·지형 구분 없음)."""
    if not cands:
        return cands
    umax = max(c["usage"] for c in cands)
    for c in cands:
        central = 1 - min(c["dc"] / wr, 1)
        c["score"] = 0.45 * (c["usage"] / umax) + 0.40 * c["quality"] + 0.15 * central
        if me is not None:
            c["detour"] = math.hypot(c["x"] - me[0], c["y"] - me[1])
            c["score"] -= 0.15 * min(c["detour"] / (2 * wr), 1)
    cands.sort(key=lambda c: c["score"], reverse=True)
    return cands
