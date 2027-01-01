"""비행기 경로 인식 + 낙하 계획.

1) find_line()  : 지도 스크린샷에서 비행기 경로(지도를 가로지르는 흰 직선/점선)를 찾아 게임 좌표(cm)로.
2) make_plan()  : 경로와 목적지(핑) → 어디서 뛰어내릴지, 한 번에 못 가면 고정 차량 타고 가는 길.

낙하 방법 (프로게이머 낙하 공략 기준, 지도의 작은 한 칸 = 100m):
  - 목적지가 경로에서 600m 안: 지도 마커 거리 600m 에 점프 → 205km/h 유지하며 목적지로 직선 비행
    → 목적지 약 100m 전에서 수직 낙하
  - 600m 넘게 떨어져 있으면: 마커 거리 900~800m 에 점프 → 180km/h 로 비행 → 100m 전 수직 낙하
  - 그보다 멀면 최대 활공 (약 1,200m, 미라마 1,125m), 그래도 못 가면 고정 차량
  → 환경 변수 ZB_JUMP_FAST(600) / ZB_JUMP_MID(900) / ZB_JUMP_MAX 로 바꿀 수 있음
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
_RANGE = {"erangel": (600, 1200), "miramar": (600, 1125), "taego": (600, 1200), "rondo": (600, 1200)}
MID_M = 900             # 600m 로 못 갈 때 점프하는 마커 거리 (900~800m)
SPEED_FAST, SPEED_MID = 205, 180   # 비행할 때 유지할 속도 km/h
DROP_M = 100            # 목적지 이만큼 전에서 수직 낙하
GLIDE_MPS = 25.0        # 낙하 중 옆으로 가는 평균 속도 (자유낙하 + 낙하산, 대략) — 선택지 비교용
ROAD = 1.25             # 차는 직선이 아니라 길로 감 (대략 25% 더)
RUN_ROUTE = 1.1
CAR_BOARD_S = 8         # 차에 타고 출발하기까지


def ranges(map_key: str) -> tuple[float, float]:
    fast, mx = _RANGE.get(map_key, (600, 1200))
    return float(os.environ.get("ZB_JUMP_FAST") or fast), float(os.environ.get("ZB_JUMP_MAX") or mx)


def mid_range() -> float:
    return float(os.environ.get("ZB_JUMP_MID") or MID_M)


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
    # 비행 방향: 경로 시작의 흰 점 / 끝의 흰 화살표로 판단 → d 를 비행 방향으로 맞춤
    sgn = _direction(shot, p, d)
    if sgn < 0:
        d = -d
    # 화면 → 지도 px → 게임 좌표
    A = np.asarray(M, float)
    q0 = A @ np.array([p[0], p[1], 1.0])
    q1 = A @ np.array([p[0] + d[0] * 100, p[1] + d[1] * 100, 1.0])
    w0 = maps.px_to_world(map_key, q0[0], q0[1], size)
    w1 = maps.px_to_world(map_key, q1[0], q1[1], size)
    seg = _clip_to_map(w0, w1, maps.MAPS[map_key].size_cm)
    return None if seg is None else FlightLine(seg, sgn != 0)


class FlightLine(tuple):
    """(ax, ay, bx, by). directed=True 면 a → b 가 실제 비행 방향 (a 쪽에서 출발)."""
    def __new__(cls, seg, directed=False):
        t = super().__new__(cls, seg)
        t.directed = directed
        return t

    def __reduce__(self):
        return (FlightLine, (tuple(self), self.directed))


def _direction(shot, p, d) -> int:
    """화면 직선 (p, d) 위 비행기 경로의 방향. 대기실 지도의 경로는 출발점에 흰 동그라미, 끝에 흰 화살표가 있다.
    → +1 (d 쪽으로 비행) / -1 (반대) / 0 (모름: 둘 다 못 찾았거나 서로 안 맞음)
    동그라미와 화살표는 선보다 두꺼운 흰 덩어리 → 덩어리 안쪽 반지름 R 과, 선이 끊기는 바깥쪽으로 흰색이
    뻗은 길이를 비교: 동그라미는 약 R, 화살표(삼각형)는 꼭짓점까지 약 2R."""
    h, w = shot.shape[:2]
    d = np.asarray(d, float) / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    p = np.asarray(p, float)
    L = math.hypot(w, h)
    a, b = tuple((p - d * L).astype(int)), tuple((p + d * L).astype(int))
    band = np.zeros((h, w), np.uint8)
    cv2.line(band, a, b, 255, max(int(L * 0.02), 21))
    near = np.zeros((h, w), np.uint8)
    cv2.line(near, a, b, 255, 5)
    hsv = cv2.cvtColor(shot, cv2.COLOR_BGR2HSV)
    white = cv2.bitwise_and(cv2.inRange(hsv, (0, 0, LINE_V_MIN), (180, LINE_S_MAX + 10, 255)), band)
    red = cv2.inRange(hsv, (0, 120, 120), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 120), (180, 255, 255))
    del hsv
    line_px = ((white > 0) | (red > 0)) & (near > 0)          # 경로 선 (흰 + 빨강 점선)
    del red
    dt = cv2.distanceTransform((white > 0).astype(np.uint8), cv2.DIST_L2, 5)
    v = dt[(white > 0) & (near > 0)]
    if len(v) < 30:
        return 0
    base = max(float(np.percentile(v, 75)), 1.0)               # 선 굵기의 절반쯤
    num, lab = cv2.connectedComponents(((dt >= 1.9 * base) * 255).astype(np.uint8))
    ly, lx = np.nonzero(line_px)
    lt = (np.column_stack([lx, ly]) - p) @ d
    if len(lt) < 30:
        return 0
    t_lo, t_hi = np.percentile(lt, 0.5), np.percentile(lt, 99.5)     # 경로 선의 양 끝
    wy, wx = np.nonzero(white)
    wP = np.column_stack([wx, wy]).astype(float)
    votes = []
    for i in range(1, min(num, 400)):
        ys, xs = np.nonzero(lab == i)
        k = int(np.argmax(dt[ys, xs]))
        R = float(dt[ys[k], xs[k]])
        c = np.array([xs[k], ys[k]], float)
        if abs((c - p) @ n) > max(R, 4):
            continue                          # 선 위가 아님
        tc = (c - p) @ d
        nf = int(((lt > tc + 1.5 * R) & (lt < tc + 8 * R)).sum())
        nb = int(((lt < tc - 1.5 * R) & (lt > tc - 8 * R)).sum())
        if max(nf, nb) < 1.5 * R or min(nf, nb) > 0.25 * max(nf, nb):
            continue                          # 선 중간 (양쪽으로 선이 이어짐) → 끝이 아님
        out = 1 if nf < nb else -1            # 선이 끊기는 쪽 = 바깥
        if (t_hi - tc if out > 0 else tc - t_lo) > 6 * R:
            continue                          # 경로 전체의 끝이 아님 (중간에 끊긴 곳, 다른 흰 덩어리)
        rel = wP - c
        tt = rel @ d * out
        m = (np.abs(rel @ n) < 2 * R) & (tt > 0) & (tt < 5 * R)
        if not m.any():
            continue
        ts = np.sort(tt[m])
        gap = np.nonzero(np.diff(ts) > 1.5)[0]
        ext = ts[gap[0]] if len(gap) else ts[-1]   # 이어진 흰색까지만
        ratio = ext / R
        if ratio < 1.35:
            votes.append(-out)                # 출발점 동그라미: 반대쪽으로 날아감
        elif ratio > 1.6:
            votes.append(out)                 # 끝 화살표: 바깥쪽으로 날아감
    if votes and all(x == votes[0] for x in votes):
        return votes[0]
    return 0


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
    jump_r: float = 0.0  # 차량까지 마커 거리가 이 값이 되는 순간 점프 (600/900m, 0 = 차량이 비행기 옆일 때)
    speed: int = 0


@dataclass
class Plan:
    line: tuple
    target: tuple
    d: float                   # 경로 ↔ 목적지 최단 거리 (m)
    foot: tuple                # 경로 위 목적지와 가장 가까운 점
    status: str                # fast(600m 안) / mid(900m 안) / glide / far
    fast_m: float
    max_m: float
    mid_m: float = MID_M
    jump: list = field(default_factory=list)    # 빠른 강하 점프 지점 (양쪽, 비행 방향을 모르므로)
    land: tuple | None = None  # far: 최대 활공으로 닿는 곳
    run_m: float = 0.0         # far: 그 뒤 남는 거리
    run_s: float = 0.0
    cars: list = field(default_factory=list)
    directed: bool = False     # 비행 방향을 알아서 점프 지점이 하나


def _foot(line, p):
    ax, ay, bx, by = line
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = min(1.0, max(0.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    f = (ax + dx * t, ay + dy * t)
    return f, math.hypot(p[0] - f[0], p[1] - f[1]) / 100


def _jumps(foot, u, d, r, directed=False):
    """마커까지 거리가 r m 일 때의 경로 위 점. 비행 방향을 알면 먼저 지나는 한 점, 모르면 양쪽 두 점.
    r < d 면 가장 가까운 점."""
    s = math.sqrt(max(r * r - d * d, 0)) * 100
    if s < 1:
        return [foot]
    first = (foot[0] - u[0] * s, foot[1] - u[1] * s)
    return [first] if directed else [first, (foot[0] + u[0] * s, foot[1] + u[1] * s)]


def make_plan(map_key: str, line, target) -> Plan:
    fast, mx = ranges(map_key)
    mid = min(max(mid_range(), fast), mx)
    foot, d = _foot(line, target)
    ax, ay, bx, by = line
    L = math.hypot(bx - ax, by - ay)
    u = ((bx - ax) / L, (by - ay) / L)
    status = "fast" if d <= fast else "mid" if d <= mid else "glide" if d <= mx else "far"
    plan = Plan(line, target, d, foot, status, fast, mx, mid)
    plan.directed = bool(getattr(line, "directed", False))
    if status == "fast":
        plan.jump = _jumps(foot, u, d, fast, plan.directed)
        return plan
    if status == "mid":
        plan.jump = _jumps(foot, u, d, mid, plan.directed)
        return plan
    if status == "glide":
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
    plan.cars = sorted(opts, key=lambda o: o.total_s)[:1]   # 가장 빠른 차 하나만
    for o in plan.cars:   # 차량도 목적지처럼: 600m/900m 안이면 그 거리에서 일찍 점프
        for r, v in ((fast, SPEED_FAST), (mid, SPEED_MID)):
            if o.glide_m <= r:
                o.jump_r, o.speed = r, v
                cf, _ = _foot(line, (o.vehicle.x, o.vehicle.y))
                o.jump = _jumps(cf, u, o.glide_m, r, True)[0] if plan.directed else cf
                break
    return plan


def plan_lines(plan: Plan, map_key: str, target_label: str) -> list[str]:
    from . import towns
    where = towns.describe(map_key, *plan.target)
    out = [f"**🎯 목적지 — {target_label}**" + (f" · {where}" if where else ""),
           f"비행기 경로에서 **{plan.d:,.0f}m** 떨어져 있어요", ""]
    if plan.status in ("fast", "mid"):
        r, v = (plan.fast_m, SPEED_FAST) if plan.status == "fast" else (plan.mid_m, SPEED_MID)
        out += ["✅ **바로 내려갈 수 있어요**" if plan.status == "fast" else "🪂 **조금 멀어요 — 멀리 날아가기**",
                (f"> 1️⃣ 지도 마커 거리가 줄어들다가 **{r:,.0f}m**가 되는 순간 점프 (지도의 **JUMP** 지점)"
                 if plan.directed else
                 f"> 1️⃣ 지도 마커 거리가 줄어들다가 **{r:,.0f}m**가 되는 순간 점프 (지도의 **JUMP 원**에 비행기가 들어올 때)"),
                f"> 2️⃣ 목적지 쪽으로 **{v}km/h** 를 유지하며 직선으로 비행",
                f"> 3️⃣ 목적지 **약 {DROP_M}m 전** (지도 작은 칸 1칸, **DROP 원**) 에서 **수직 낙하**"]
    elif plan.status == "glide":
        out += ["🪂 **최대 활공으로 갈 수 있어요**",
                f"> 목적지가 비행기 **바로 옆**에 올 때(마커 거리가 가장 짧은 **{plan.d:,.0f}m**) 바로 점프",
                "> 　 낙하산을 일찍 펴고 목적지 쪽으로 쭉 활공"]
    else:
        out += [f"❌ **한 번에는 못 가요** — 최대 활공(약 {plan.max_m:,.0f}m)해도 **{plan.run_m:,.0f}m** 모자라요"]
        if plan.cars:
            o = plan.cars[0]                      # 가장 빨리 도착하는 차 하나만
            w = vh.where(map_key, o.vehicle)
            out += ["", "**🚗 고정 차량 타고 가기 (가장 빠른 길)**",
                    f"> **{o.vehicle.name}**" + (f" ({w})" if w else ""),
                    (f"> 　 차량까지 마커 거리가 **{o.jump_r:,.0f}m**가 되는 순간 점프"
                     + (" (지도의 **JUMP** 지점)" if plan.directed else " (지도의 **JUMP 원**에 비행기가 들어올 때)")
                     + f" → **{o.speed}km/h** 로 비행 → 차량 약 {DROP_M}m 전 수직 낙하"
                     if o.jump_r else f"> 　 차량이 비행기 옆에 올 때 점프 → 경로에서 **{o.glide_m:,.0f}m** 활공"),
                    f"> 　 차량 → 목적지 **{o.drive_m:,.0f}m**　🚗 약 {o.drive_m * ROAD / mk.CAR_MPS:,.0f}초 "
                    f"· 착지까지 합쳐 약 {o.total_s:,.0f}초"]
        else:
            out += [f"> 🏃 목적지 쪽으로 최대 활공 후 **{plan.run_m:,.0f}m** 달리기 (약 {plan.run_s:,.0f}초)"]
    if plan.status in ("fast", "mid"):
        out.append("> 💡 착지: 총 바로 위면 발차기 자세로 구르기 줄이기 · 턱·창문은 점프로 바로 넘기")
    if plan.status in ("fast", "mid"):
        out.append(f"-# 프로 낙하 공략 기준 · 거리·방향에 따라 속도와 수직 낙하 시점은 조금씩 조절")
    else:
        out.append(f"-# 최대 활공 ~{plan.max_m:,.0f}m · 시간은 대략 · 차량은 매 판 고정 생성 자리")
    return out
