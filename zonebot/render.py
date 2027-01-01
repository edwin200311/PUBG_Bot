"""결과 지도 이미지 그리기 (공식 지도 위에 자기장, 1~3순위, 내 위치, 핑, 거리선)."""
from __future__ import annotations

import cv2
import numpy as np

from . import maps

COLORS = {1: (0, 200, 255), 2: (220, 220, 220), 3: (60, 130, 205),   # 금/은/동 (BGR)
          4: (120, 220, 120), 5: (120, 220, 120)}                     # 지형 꿀자리 (연두)
TEAM_BGR = {"빨강": (60, 60, 235), "주황": (0, 140, 255), "노랑": (0, 220, 255), "연두": (40, 230, 160),
            "초록": (90, 200, 70), "청록": (180, 200, 40), "하늘": (240, 200, 80), "파랑": (255, 140, 40),
            "보라": (220, 90, 160), "분홍": (190, 110, 250)}


def _label(img, text, p, color=(255, 255, 255), taken: list | None = None) -> bool:
    """글자 상자 그리기. taken 이 주어지면 이미 그린 상자와 겹칠 때 그리지 않고 False."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
    x, y = int(p[0] - tw / 2), int(p[1] + th / 2)
    if taken is not None:
        box = (x - 4, y - th - 4, x + tw + 4, y + 5)
        if any(not (box[2] < b[0] or b[2] < box[0] or box[3] < b[1] or b[3] < box[1]) for b in taken):
            return False
        taken.append(box)
    cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + 5), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.6, color, 1, cv2.LINE_AA)
    return True


ROOM_BGR = (230, 70, 180)   # 비밀의 방 (보라)
CAR_BGR = (0, 140, 255)     # 고정 차량 (주황) — 차 종류와 상관없이 아이콘 하나로 통일
JUMP_BGR = (80, 220, 60)    # 점프 지점 (초록)
TARGET_BGR = (40, 40, 240)  # 목적지 (빨강)


def car_icon(img, p, scale: float = 1.0, num: str | None = None) -> None:
    """차량 아이콘 (UAZ·다시아·쿠페 등 모두 같은 모양): 주황 원 안에 옆에서 본 흰 자동차."""
    x, y = int(p[0]), int(p[1])
    s = scale
    cv2.circle(img, (x, y), int(15 * s), (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), int(13 * s), CAR_BGR, -1, cv2.LINE_AA)
    body = np.array([[-10, 4], [-10, -1], [-6, -2], [-3, -7], [5, -7], [8, -2], [10, -1], [10, 4]], float)
    cv2.fillPoly(img, [(body * s + (x, y)).astype(np.int32)], (255, 255, 255), cv2.LINE_AA)
    win = np.array([[-2, -2], [-1, -5], [4, -5], [6, -2]], float)            # 창문
    cv2.fillPoly(img, [(win * s + (x, y)).astype(np.int32)], CAR_BGR, cv2.LINE_AA)
    for dx in (-5.5, 5.5):                                                  # 바퀴
        cv2.circle(img, (int(x + dx * s), int(y + 4 * s)), max(2, int(3 * s)), (30, 30, 30), -1, cv2.LINE_AA)
    if num:
        cv2.circle(img, (int(x + 12 * s), int(y - 12 * s)), int(8 * s), (0, 0, 0), -1, cv2.LINE_AA)
        cv2.putText(img, num, (int(x + 9 * s), int(y - 8 * s)), cv2.FONT_HERSHEY_DUPLEX, 0.4 * s,
                    (255, 255, 255), 1, cv2.LINE_AA)


def _dashed(img, a, b, color, th=2, dash=12, gap=8):
    a, b = np.array(a, float), np.array(b, float)
    L = float(np.linalg.norm(b - a))
    if L < 1:
        return
    d = (b - a) / L
    t = 0.0
    while t < L:
        p0, p1 = a + d * t, a + d * min(t + dash, L)
        cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), color, th, cv2.LINE_AA)
        t += dash + gap


def _paste_screenshot(img, bg, x0: int, y0: int, f: float, shot=None) -> None:
    """올린 스크린샷을 같은 위치에 겹쳐 그린다 (공식 저해상도 지도보다 훨씬 선명).
    bg = (JPEG bytes, A) — A: 지도 px → 스크린샷 px (2x3). 스크린샷 밖은 공식 지도로 남는다."""
    jpg, A = bg[0], bg[1]
    hud = bg[2] if len(bg) > 2 else []
    if shot is None:      # 첫 분석 때는 이미 풀린 이미지를 받아 다시 풀지 않음 (속도)
        shot = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    if shot is None:
        return
    # 결과 이미지 px (u, v) → 지도 px (x0 + u/f, y0 + v/f) → 스크린샷 px
    T = np.asarray(A, np.float64) @ np.array([[1 / f, 0, x0], [0, 1 / f, y0], [0, 0, 1]])
    size = (img.shape[1], img.shape[0])
    warped = cv2.warpAffine(shot, T, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    src = np.full(shot.shape[:2], 255, np.uint8)
    for x0_, y0_, x1_, y1_ in hud:            # 게임 UI 부분은 공식 지도로 둔다
        src[y0_:y1_, x0_:x1_] = 0
    mask = cv2.warpAffine(src, T, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    img[mask > 0] = warped[mask > 0]


def render(map_key: str, white=None, blue=None, spots=(), me=None, pings=(), out_size: int = 900,
           me_label: str | None = None, rooms=(), bg=None, cars=(), flight=None, bg_img=None) -> bytes:
    """me: (x, y) 게임 좌표, pings: [(x, y, 색이름, 거리m[, 라벨])] — 나 외의 아이콘들
    rooms: [(x, y, 번호, 거리m 또는 None)] — 비밀의 방
    bg: (스크린샷 JPEG, 지도px→스크린샷px 2x3) 가 있으면 배경을 스크린샷으로 (선명)
    cars: [(x, y, 거리m 또는 None)] — 고정 차량 (거리가 있으면 내 위치에서 선)
    flight: {line, fast_m, max_m, jump, target, route} — 낙하 계획"""
    pings = [tuple(p) + ("",) * (5 - len(p)) for p in pings]
    ref = maps.load_image(map_key)
    S = ref.shape[1]
    k = S / maps.MAPS[map_key].size_cm

    # 보여 줄 영역: 흰 원 + 내 위치 + 핑 + 추천 자리를 모두 포함
    xs, ys = [], []
    if white is not None:
        xs += [(white.x - white.r * 1.3) * k, (white.x + white.r * 1.3) * k]
        ys += [(white.y - white.r * 1.3) * k, (white.y + white.r * 1.3) * k]
    for p in ([me] if me else []) + [(p[0], p[1]) for p in pings] + [(s.x, s.y) for s in spots] \
            + [(r[0], r[1]) for r in rooms] + [(c[0], c[1]) for c in cars] \
            + ([flight["target"]] + list(flight.get("jump", [])) + [q for seg in flight.get("route", ()) for q in seg]
               if flight else []):
        xs.append(p[0] * k); ys.append(p[1] * k)
    if flight and flight.get("jump_r"):
        tx, ty = flight.get("jump_c") or flight["target"]
        rr = flight["jump_r"] * 100
        xs += [(tx - rr) * k, (tx + rr) * k]; ys += [(ty - rr) * k, (ty + rr) * k]
    if not xs:
        xs, ys = [0, S], [0, S]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.15 + 15
    half = max(half, 40)
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x1, y1 = int(min(cx + half, S)), int(min(cy + half, S))
    crop = ref[y0:y1, x0:x1]
    f = out_size / max(crop.shape[:2])
    img = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    if bg is not None:
        _paste_screenshot(img, bg, x0, y0, f, bg_img)

    def P(x, y):
        return int((x * k - x0) * f), int((y * k - y0) * f)

    if blue is not None:
        cv2.circle(img, P(blue.x, blue.y), int(blue.r * k * f), (255, 120, 40), 3, cv2.LINE_AA)
    if white is not None:
        cv2.circle(img, P(white.x, white.y), int(white.r * k * f), (255, 255, 255), 2, cv2.LINE_AA)

    taken: list = []
    if flight:
        _draw_flight(img, flight, P, k * f, taken)
    # 거리선 (가까운 아이콘부터, 글자가 겹치면 선 위 다른 자리로 옮기고 그래도 겹치면 생략)
    if me is not None:
        pm = P(*me)
        for (x, y, color, d, _lb) in sorted(pings, key=lambda p: p[3]):
            pp = P(x, y)
            cv2.line(img, pm, pp, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.line(img, pm, pp, TEAM_BGR.get(color, (255, 255, 255)), 2, cv2.LINE_AA)
        for (x, y, color, d, _lb) in sorted(pings, key=lambda p: p[3]):
            pp = P(x, y)
            for t in (0.5, 0.62, 0.38, 0.75, 0.25):
                if _label(img, f"{d:,.0f}m", (pm[0] + (pp[0] - pm[0]) * t, pm[1] + (pp[1] - pm[1]) * t),
                          taken=taken):
                    break

    for (x, y, color, _, lb) in pings:
        pp = P(x, y)
        c = TEAM_BGR.get(color, (255, 255, 255))
        cv2.circle(img, (pp[0], pp[1] - 14), 9, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (pp[0], pp[1] - 14), 7, c, -1, cv2.LINE_AA)
        cv2.line(img, (pp[0], pp[1] - 7), pp, c, 3, cv2.LINE_AA)
        if lb:
            for dx, dy in ((18, -22), (-18, -22), (18, 4), (-18, 4)):
                if _label(img, lb, (pp[0] + dx, pp[1] + dy), c, taken=taken):
                    break

    # 비밀의 방: 보라 네모 + 번호, 내 위치에서 선과 거리
    for (x, y, no, d) in rooms:
        p = P(x, y)
        if me is not None and d is not None:
            pm = P(*me)
            cv2.line(img, pm, p, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.line(img, pm, p, ROOM_BGR, 2, cv2.LINE_AA)
            for t in (0.5, 0.62, 0.38, 0.75, 0.25):
                if _label(img, f"{d:,.0f}m", (pm[0] + (p[0] - pm[0]) * t, pm[1] + (p[1] - pm[1]) * t),
                          taken=taken):
                    break
    for (x, y, no, d) in rooms:
        p = P(x, y)
        cv2.rectangle(img, (p[0] - 12, p[1] - 12), (p[0] + 12, p[1] + 12), (0, 0, 0), -1)
        cv2.rectangle(img, (p[0] - 10, p[1] - 10), (p[0] + 10, p[1] + 10), ROOM_BGR, -1)
        t = str(no)
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
        cv2.putText(img, t, (p[0] - tw // 2, p[1] + th // 2), cv2.FONT_HERSHEY_DUPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # 고정 차량 (모두 같은 아이콘), 내 위치에서 선과 거리
    for (x, y, d, *_n) in cars:
        if me is not None and d is not None:
            pm, p = P(*me), P(x, y)
            _dashed(img, pm, p, (0, 0, 0), 4)
            _dashed(img, pm, p, CAR_BGR, 2)
            for t in (0.5, 0.62, 0.38, 0.75, 0.25):
                if _label(img, f"{d:,.0f}m", (pm[0] + (p[0] - pm[0]) * t, pm[1] + (p[1] - pm[1]) * t),
                          taken=taken):
                    break
    for c in cars:                       # (x, y, 거리[, 번호])
        car_icon(img, P(c[0], c[1]), num=c[3] if len(c) > 3 else None)

    for s in sorted(spots, key=lambda s: -s.rank):
        p = P(s.x, s.y)
        c = COLORS.get(s.rank, (200, 200, 200))
        if me is not None:
            cv2.line(img, P(*me), p, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.circle(img, p, 17, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, p, 15, c, -1, cv2.LINE_AA)
        t = str(s.rank)
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
        cv2.putText(img, t, (p[0] - tw // 2, p[1] + th // 2), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)

    if me is not None:
        pm = P(*me)
        cv2.circle(img, pm, 11, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, pm, 9, (60, 60, 255), -1, cv2.LINE_AA)
        cv2.circle(img, pm, 3, (255, 255, 255), -1, cv2.LINE_AA)
        _label(img, f"{me_label} (ME)" if me_label else "ME", (pm[0], pm[1] + 24), (120, 120, 255))

    # 축척 막대 (100m 또는 500m)
    for meters in (1000, 500, 200, 100):
        L = meters * 100 * k * f
        if L <= img.shape[1] * 0.3:
            break
    h = img.shape[0]
    cv2.rectangle(img, (14, h - 40), (int(30 + L), h - 12), (0, 0, 0), -1)
    cv2.line(img, (22, h - 20), (int(22 + L), h - 20), (255, 255, 255), 3)
    cv2.putText(img, f"{meters}m", (24, h - 25), cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])   # PNG 보다 5배 작아 업로드가 빠름
    return buf.tobytes()


def _draw_flight(img, fl, P, px_per_cm, taken):
    """비행기 경로 + 낙하 가능 범위 + 점프 지점 + (차량 경유) 길 + 목적지."""
    ax, ay, bx, by = fl["line"]
    a, b = np.array(P(ax, ay), float), np.array(P(bx, by), float)
    d = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    n = np.array([-d[1], d[0]])
    # 낙하 범위 띠 (옅게: 최대 활공, 조금 진하게: 빠른 강하)
    over = img.copy()
    for meters, col in ((fl["max_m"], (120, 200, 255)), (fl["fast_m"], (60, 160, 255))):
        w = meters * 100 * px_per_cm
        poly = np.array([a + n * w, b + n * w, b - n * w, a - n * w], np.int32)
        cv2.fillPoly(over, [poly], col)
        cv2.addWeighted(over, 0.18, img, 0.82, 0, img)
        over = img.copy()
    cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (0, 0, 0), 5, cv2.LINE_AA)
    _dashed(img, a, b, (255, 255, 255), 3, 16, 8)
    if fl.get("dir"):             # 비행 방향 화살표 (점프 지점 바로 앞)
        u = (b - a) / max(np.linalg.norm(b - a), 1)
        for q in fl.get("jump", ())[:1]:
            j = np.array(P(*q), float)
            cv2.arrowedLine(img, tuple((j - u * 70).astype(int)), tuple((j - u * 18).astype(int)), (0, 0, 0), 7,
                            cv2.LINE_AA, tipLength=0.45)
            cv2.arrowedLine(img, tuple((j - u * 70).astype(int)), tuple((j - u * 18).astype(int)), (255, 255, 255), 3,
                            cv2.LINE_AA, tipLength=0.45)
    for seg in fl.get("route", ()):
        pts = [P(*q) for q in seg]
        for p0, p1 in zip(pts, pts[1:]):
            _dashed(img, p0, p1, (0, 0, 0), 5)
            _dashed(img, p0, p1, (60, 230, 255), 3)
    for q in fl.get("jump", ()):
        p = P(*q)
        cv2.circle(img, p, 11, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, p, 9, JUMP_BGR, -1, cv2.LINE_AA)
        _label(img, "JUMP", (p[0], p[1] - 24), JUMP_BGR, taken=taken)
    p = P(*fl["target"])
    if fl.get("jump_r"):          # 비행기가 이 원에 들어오는 순간 점프 (목적지 또는 차량 둘레)
        jc = fl.get("jump_c") or fl["target"]
        pc = P(*jc)
        r = int(round(abs(P(jc[0] + fl["jump_r"] * 100, jc[1])[0] - pc[0])))
        cv2.circle(img, pc, r, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.circle(img, pc, r, JUMP_BGR, 3, cv2.LINE_AA)
        _label(img, f"JUMP {fl['jump_r']:.0f}m", (pc[0], max(pc[1] - r - 16, 14)), JUMP_BGR, taken=taken)
    if fl.get("drop_m"):          # 이 원에 닿으면 수직 낙하 (목적지 100m 전)
        r = max(int(round(abs(P(fl["target"][0] + fl["drop_m"] * 100, fl["target"][1])[0] - p[0]))), 14)
        cv2.circle(img, p, r, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(img, p, r, (255, 255, 255), 2, cv2.LINE_AA)
        _label(img, f"DROP {fl['drop_m']}m", (p[0], p[1] - r - 14), (255, 255, 255), taken=taken)
    cv2.circle(img, p, 13, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, p, 11, TARGET_BGR, -1, cv2.LINE_AA)
    cv2.circle(img, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
    _label(img, "TARGET", (p[0], p[1] + 26), (120, 120, 255), taken=taken)
