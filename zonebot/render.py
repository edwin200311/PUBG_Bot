"""결과 지도 이미지 그리기 (공식 지도 위에 자기장, 1~3순위, 내 위치, 핑, 거리선)."""
from __future__ import annotations

import cv2
import numpy as np

from . import maps

COLORS = {1: (0, 200, 255), 2: (220, 220, 220), 3: (60, 130, 205)}   # 금/은/동 (BGR)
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


def _paste_screenshot(img, bg, x0: int, y0: int, f: float) -> None:
    """올린 스크린샷을 같은 위치에 겹쳐 그린다 (공식 저해상도 지도보다 훨씬 선명).
    bg = (JPEG bytes, A) — A: 지도 px → 스크린샷 px (2x3). 스크린샷 밖은 공식 지도로 남는다."""
    jpg, A = bg[0], bg[1]
    hud = bg[2] if len(bg) > 2 else []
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
           me_label: str | None = None, rooms=(), bg=None) -> bytes:
    """me: (x, y) 게임 좌표, pings: [(x, y, 색이름, 거리m[, 라벨])] — 나 외의 아이콘들
    rooms: [(x, y, 번호, 거리m 또는 None)] — 비밀의 방
    bg: (스크린샷 JPEG, 지도px→스크린샷px 2x3) 가 있으면 배경을 스크린샷으로 (선명)"""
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
            + [(r[0], r[1]) for r in rooms]:
        xs.append(p[0] * k); ys.append(p[1] * k)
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
        _paste_screenshot(img, bg, x0, y0, f)

    def P(x, y):
        return int((x * k - x0) * f), int((y * k - y0) * f)

    if blue is not None:
        cv2.circle(img, P(blue.x, blue.y), int(blue.r * k * f), (255, 120, 40), 3, cv2.LINE_AA)
    if white is not None:
        cv2.circle(img, P(white.x, white.y), int(white.r * k * f), (255, 255, 255), 2, cv2.LINE_AA)

    taken: list = []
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
