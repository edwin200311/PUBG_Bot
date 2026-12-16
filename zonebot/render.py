"""결과 지도 이미지 그리기 (공식 지도 위에 자기장 + 1~3순위 표시)."""
from __future__ import annotations

import cv2
import numpy as np

from . import maps

COLORS = {1: (0, 200, 255), 2: (220, 220, 220), 3: (60, 130, 205)}   # 금/은/동 (BGR)


def render(map_key: str, white, blue=None, spots=(), me=None, out_size: int = 900) -> bytes:
    ref = maps.load_image(map_key)
    S = ref.shape[1]
    k = S / maps.MAPS[map_key].size_cm
    wx, wy, wr = white.x * k, white.y * k, white.r * k
    half = max(wr * 1.6, 40)
    x0, y0 = int(max(wx - half, 0)), int(max(wy - half, 0))
    x1, y1 = int(min(wx + half, S)), int(min(wy + half, S))
    crop = ref[y0:y1, x0:x1]
    f = out_size / max(crop.shape[:2])
    img = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)

    def P(x, y):
        return int((x * k - x0) * f), int((y * k - y0) * f)

    if blue is not None:
        cv2.circle(img, P(blue.x, blue.y), int(blue.r * k * f), (255, 120, 40), 3, cv2.LINE_AA)
    cv2.circle(img, P(white.x, white.y), int(wr * f), (255, 255, 255), 2, cv2.LINE_AA)
    if me is not None:
        p = P(*me)
        cv2.drawMarker(img, p, (60, 60, 255), cv2.MARKER_TILTED_CROSS, 22, 3)
    for s in sorted(spots, key=lambda s: -s.rank):
        p = P(s.x, s.y)
        c = COLORS.get(s.rank, (200, 200, 200))
        cv2.circle(img, p, 17, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, p, 15, c, -1, cv2.LINE_AA)
        t = str(s.rank)
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
        cv2.putText(img, t, (p[0] - tw // 2, p[1] + th // 2), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()
