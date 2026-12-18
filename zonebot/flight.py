"""비행기 경로 인식 + 낙하 계획.

1) find_line()  : 지도 스크린샷에서 비행기 경로(지도를 가로지르는 흰 직선/점선)를 찾아 게임 좌표(cm)로.
2) make_plan()  : 경로와 목적지(핑) → 어디서 뛰어내릴지, 한 번에 못 가면 고정 차량 타고 가는 길.

낙하 거리(비행기 경로에서 옆으로 갈 수 있는 거리)는 커뮤니티 측정 근사값:
  빠른 강하 약 700m, 최대 활공 약 1,200m (plane-pal 의 낙하 범위 설정, 미라마는 625 / 1,125m)
  → 환경 변수 ZB_JUMP_FAST / ZB_JUMP_MAX 로 바꿀 수 있음
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import maps
from . import markers as mk
from . import vehicles as vh

# 맵별 (빠른 강하, 최대 활공) m
_RANGE = {"erangel": (700, 1200), "miramar": (625, 1125), "taego": (700, 1200), "rondo": (700, 1200)}
GLIDE_MPS = 25.0        # 낙하 중 옆으로 가는 평균 속도 (자유낙하 + 낙하산, 대략) — 선택지 비교용
ROAD = 1.25             # 차는 직선이 아니라 길로 감 (대략 25% 더)
RUN_ROUTE = 1.1
CAR_BOARD_S = 8         # 차에 타고 출발하기까지


def ranges(map_key: str) -> tuple[float, float]:
    fast, mx = _RANGE.get(map_key, (700, 1200))
    return float(os.environ.get("ZB_JUMP_FAST") or fast), float(os.environ.get("ZB_JUMP_MAX") or mx)


# ------------------------------------------------------------------ 인식
LINE_V_MIN = int(os.environ.get("ZB_FLIGHT_V_MIN", 190))
LINE_S_MAX = int(os.environ.get("ZB_FLIGHT_S_MAX", 50))
MIN_FILL = float(os.environ.get("ZB_FLIGHT_MIN_FILL", 0.3))   # 선 위가 이 비율 이상 흰색이어야 (점선이면 0.5 정도)


def _white_mask(shot, ref_warp, exclude_rings, hud):
    hsv = cv2.cvtColor(shot, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, LINE_V_MIN), (180, LINE_S_MAX, 255))
    del hsv
    if ref_warp is not None:     # 공식 지도에서도 흰 곳(지명 글자·도로 등)은 빼고
        rh = cv2.cvtColor(ref_warp, cv2.COLOR_BGR2HSV)
        rm = cv2.inRange(rh, (0, 0, LINE_V_MIN - 40), (180, LINE_S_MAX + 40, 255))
        del rh
        m[cv2.dilate(rm, np.ones((5, 5), np.uint8)) > 0] = 0
        m[~ref_warp.any(axis=2)] = 0          # 지도 밖(검은 여백·UI)
    for (cx, cy, r) in exclude_rings:         # 흰 원·파란 원은 빼기
        cv2.circle(m, (int(cx), int(cy)), int(r), 0, 9)
    for (x0, y0, x1, y1) in hud:
        m[y0:y1, x0:x1] = 0
    return m


def _samples(p, d, mapm, step=2.0):
    """점 p 를 지나고 방향 d 인 직선 위, 지도 영역 안의 점들"""
    h, w = mapm.shape
    L = math.hypot(w, h)
    t = np.arange(-L, L, step)
    xs, ys = p[0] + d[0] * t, p[1] + d[1] * t
    ok = (xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)
    xs, ys = xs[ok].astype(int), ys[ok].astype(int)
    inside = mapm[ys, xs] > 0
    return xs[inside], ys[inside]


def _support(p, d, near, mapm):
    xs, ys = _samples(p, d, mapm)
    if len(xs) < 20:
        return 0.0, 0
    return float((near[ys, xs] > 0).mean()), len(xs)


def find_line(shot: np.ndarray, ref_warp: np.ndarray | None, M: np.ndarray, map_key: str,
              exclude_rings=(), hud=()) -> tuple[float, float, float, float] | None:
    """→ 비행기 경로 (ax, ay, bx, by) 게임 좌표 cm (맵 끝에서 끝까지). 없으면 None."""
    m = _white_mask(shot, ref_warp, exclude_rings, hud)
    mapm = (ref_warp.any(axis=2).astype(np.uint8) * 255) if ref_warp is not None \
        else np.full(m.shape, 255, np.uint8)
    ext = math.sqrt(max(cv2.countNonZero(mapm), 1))
    if not m.any():
        return None
    near = cv2.dilate(m, np.ones((5, 5), np.uint8))
    segs = cv2.HoughLinesP(m, 1, np.pi / 720, threshold=max(30, int(ext * 0.05)),
                           minLineLength=int(ext * 0.08), maxLineGap=int(ext * 0.04))
    if segs is None:
        return None
    # 지도 px 의 크기 → 격자 간격(1km, 100m)을 화면 px 로
    size = maps.load_image(map_key).shape[1]
    scr_per_map = 1 / math.sqrt(abs(np.linalg.det(np.asarray(M)[:, :2])))
    km_px = 100000 * size / maps.MAPS[map_key].size_cm * scr_per_map

    best, best_score = None, 0.0
    tried = []
    segs = segs.reshape(-1, 4).astype(float)
    segs = segs[np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))][:200]   # 긴 것부터
    for x1, y1, x2, y2 in segs:
        d = np.array([x2 - x1, y2 - y1], float)
        if np.linalg.norm(d) < 1:
            continue
        d /= np.linalg.norm(d)
        p = np.array([x1, y1], float)
        if any(abs(abs(d @ q) - 1) < 2e-4 and abs(q[0] * (p - pp)[1] - q[1] * (p - pp)[0]) < 4 for pp, q in tried):
            continue          # 이미 본 직선
        tried.append((p, d))
        fill, n = _support(p, d, near, mapm)
        length = n * 2.0
        if fill < MIN_FILL or length < ext * 0.5:
            continue
        # 정확히 수평/수직이면 지도 격자선일 수 있음 → 1km·100m 옆에도 같은 선이 있으면 격자
        ang = math.degrees(math.atan2(d[1], d[0])) % 90
        if min(ang, 90 - ang) < 2.5:
            nrm = np.array([-d[1], d[0]])
            grid = False
            for gap in (km_px, km_px / 10):
                if gap < 12:
                    continue
                side = max(_support(p + nrm * gap, d, near, mapm)[0], _support(p - nrm * gap, d, near, mapm)[0])
                grid |= side > fill * 0.6
            if grid:
                continue
        score = fill * length
        if score > best_score:
            best, best_score = (p, d), score
    if best is None:
        return None
    # 선 근처 흰 점들로 정밀하게 다시 맞춤
    p, d = best
    ys, xs = np.nonzero(m)
    nrm = np.array([-d[1], d[0]])
    dist = np.abs((xs - p[0]) * nrm[0] + (ys - p[1]) * nrm[1])
    sel = dist < 4
    if sel.sum() >= 20:
        vx, vy, x0, y0 = cv2.fitLine(np.column_stack([xs[sel], ys[sel]]).astype(np.float32),
                                     cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        p, d = np.array([x0, y0], float), np.array([vx, vy], float)
    # 화면 → 지도 px → 게임 좌표
    A = np.asarray(M, float)
    q0 = A @ np.array([p[0], p[1], 1.0])
    q1 = A @ np.array([p[0] + d[0] * 100, p[1] + d[1] * 100, 1.0])
    w0 = maps.px_to_world(map_key, q0[0], q0[1], size)
    w1 = maps.px_to_world(map_key, q1[0], q1[1], size)
    return _clip_to_map(w0, w1, maps.MAPS[map_key].size_cm)


def _clip_to_map(a, b, S):
    """a, b 를 지나는 직선을 맵 네모(0~S) 끝에서 끝까지로."""
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    ts = []
    for t in ([(-ax) / dx, (S - ax) / dx] if abs(dx) > 1e-9 else []) + \
             ([(-ay) / dy, (S - ay) / dy] if abs(dy) > 1e-9 else []):
        x, y = ax + dx * t, ay + dy * t
        if -1 <= x <= S + 1 and -1 <= y <= S + 1:
            ts.append(t)
    if len(ts) < 2:
        return None
    t0, t1 = min(ts), max(ts)
    return (ax + dx * t0, ay + dy * t0, ax + dx * t1, ay + dy * t1)


# ------------------------------------------------------------------ 계획
@dataclass
class CarOption:
    vehicle: vh.Vehicle
    jump: tuple          # 경로 위 점프 지점 (cm)
    glide_m: float       # 경로 → 차량
    drive_m: float       # 차량 → 목적지 (직선)
    total_s: float


@dataclass
class Plan:
    line: tuple
    target: tuple
    d: float                   # 경로 ↔ 목적지 최단 거리 (m)
    foot: tuple                # 경로 위 목적지와 가장 가까운 점
    status: str                # fast / glide / far
    fast_m: float
    max_m: float
    jump: list = field(default_factory=list)    # 빠른 강하 점프 지점 (양쪽, 비행 방향을 모르므로)
    land: tuple | None = None  # far: 최대 활공으로 닿는 곳
    run_m: float = 0.0         # far: 그 뒤 남는 거리
    run_s: float = 0.0
    cars: list = field(default_factory=list)


def _foot(line, p):
    ax, ay, bx, by = line
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = min(1.0, max(0.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    f = (ax + dx * t, ay + dy * t)
    return f, math.hypot(p[0] - f[0], p[1] - f[1]) / 100


def make_plan(map_key: str, line, target) -> Plan:
    fast, mx = ranges(map_key)
    foot, d = _foot(line, target)
    ax, ay, bx, by = line
    L = math.hypot(bx - ax, by - ay)
    u = ((bx - ax) / L, (by - ay) / L)
    plan = Plan(line, target, d, foot, "fast" if d <= fast else "glide" if d <= mx else "far", fast, mx)
    if d <= fast:
        # 마커까지 'fast' m 남았을 때 점프 → 경로 위 두 점 (어느 쪽에서 오든)
        s = math.sqrt(max(fast * fast - d * d, 0)) * 100
        plan.jump = [(foot[0] - u[0] * s, foot[1] - u[1] * s), (foot[0] + u[0] * s, foot[1] + u[1] * s)]
        return plan
    if d <= mx:
        plan.jump = [foot]
        return plan
    # 한 번에 못 감: 최대 활공 후 달리기 vs 고정 차량
    k = mx / d
    plan.land = (foot[0] + (target[0] - foot[0]) * k, foot[1] + (target[1] - foot[1]) * k)
    plan.run_m = d - mx
    plan.run_s = mx / GLIDE_MPS + plan.run_m * RUN_ROUTE / mk.RUN_MPS
    opts = []
    for v in vh.all_(map_key, "land"):
        jf, g = _foot(line, (v.x, v.y))
        if g > mx:
            continue
        drive = math.hypot(v.x - target[0], v.y - target[1]) / 100
        if drive >= d:            # 목적지에서 더 멀어지는 차는 의미 없음
            continue
        t = g / GLIDE_MPS + CAR_BOARD_S + drive * ROAD / mk.CAR_MPS
        if t < plan.run_s:
            opts.append(CarOption(v, jf, g, drive, t))
    plan.cars = sorted(opts, key=lambda o: o.total_s)[:3]
    return plan


def plan_lines(plan: Plan, map_key: str, target_label: str) -> list[str]:
    from . import towns
    where = towns.describe(map_key, *plan.target)
    out = [f"**🎯 목적지 — {target_label}**" + (f" · {where}" if where else ""),
           f"비행기 경로에서 **{plan.d:,.0f}m** 떨어져 있어요", ""]
    if plan.status == "fast":
        out += ["✅ **바로 내려갈 수 있어요**",
                f"> 🪂 지도 마커까지 거리가 **{plan.fast_m:,.0f}m**가 되면 점프 (목적지를 지나치기 전에)",
                "> 　 목적지를 향해 머리를 숙이고 빠르게 강하"]
    elif plan.status == "glide":
        out += ["🪂 **최대 활공으로 갈 수 있어요**",
                f"> 목적지가 비행기 **바로 옆**에 올 때(마커 거리가 가장 짧은 **{plan.d:,.0f}m**) 바로 점프",
                "> 　 낙하산을 일찍 펴고 목적지 쪽으로 쭉 활공"]
    else:
        out += [f"❌ **한 번에는 못 가요** — 최대 활공(약 {plan.max_m:,.0f}m)해도 **{plan.run_m:,.0f}m** 모자라요"]
        if plan.cars:
            out += ["", "**🚗 고정 차량 타고 가기**"]
            medal = {0: "🥇", 1: "🥈", 2: "🥉"}
            for i, o in enumerate(plan.cars):
                w = vh.where(map_key, o.vehicle)
                out.append(f"> {medal.get(i, '·')} **{o.vehicle.name}**" + (f" ({w})" if w else ""))
                out.append(f"> 　 차량이 비행기 옆에 올 때 점프 → 경로에서 **{o.glide_m:,.0f}m** 활공")
                out.append(f"> 　 차량 → 목적지 **{o.drive_m:,.0f}m**　🚗 약 {o.drive_m * ROAD / mk.CAR_MPS:,.0f}초 "
                           f"· 착지까지 합쳐 약 {o.total_s:,.0f}초")
            out.append(f"> 🏃 차 없이: 최대 활공 후 {plan.run_m:,.0f}m 달리기 약 {plan.run_s:,.0f}초")
        else:
            out += [f"> 🏃 목적지 쪽으로 최대 활공 후 **{plan.run_m:,.0f}m** 달리기 (약 {plan.run_s:,.0f}초)",
                    "> 　 경로 근처에 더 빠른 고정 차량이 없어요"]
    out.append(f"-# 낙하 거리는 커뮤니티 측정 근사값 (빠른 강하 ~{plan.fast_m:,.0f}m · 최대 활공 ~{plan.max_m:,.0f}m), "
               "시간은 대략 · 차량은 매 판 고정 생성 자리")
    return out
