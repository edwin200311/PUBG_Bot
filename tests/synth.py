"""테스트용 가짜 스크린샷 생성."""
import cv2
import numpy as np
from zonebot import maps


def make_shot(key="erangel", white=(400000, 450000, 90000), blue=(380000, 420000, 200000),
              zoom=2.0, center=(420000, 440000), size=(1920, 1080), seed=0, grid=True, icons=(), banner=None,
              flight=None, dash=(16, 10), flight_color=(245, 245, 245), flight_ends=False):
    """icons: [(kind('player'|'ping'|'dot'), BGR색, wx, wy)] — dot = 전체 지도에서 보이는 꽉 찬 원
    banner: 화면 가운데 노란 안내 글자 (예: 'WARNING! RED ZONE ACTIVATED!')
    flight: ((wx1, wy1), (wx2, wy2)) 비행기 경로 (흰 점선, 화면 끝까지), dash=(선 길이, 빈칸) px
    flight_ends: 대기실처럼 1 → 2 구간만 그리고 출발점에 흰 동그라미, 끝에 흰 화살표"""
    ref = maps.load_image(key)
    S = ref.shape[1]
    k = S / maps.MAPS[key].size_cm
    big = cv2.resize(ref, None, fx=zoom * 1.6, fy=zoom * 1.6, interpolation=cv2.INTER_CUBIC)
    f = zoom * 1.6                         # 지도 px → 화면 px 배율
    # 지도 영역 (화면 가운데 1000x1000 정사각형)
    mh = mw = min(size) - 80
    ox, oy = (size[0] - mw) // 2, 40
    cx, cy = center[0] * k * f, center[1] * k * f
    x0, y0 = int(cx - mw / 2), int(cy - mh / 2)
    canvas = np.full((size[1], size[0], 3), 25, np.uint8)
    pad = np.zeros((mh, mw, 3), np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + mw, big.shape[1]), min(y0 + mh, big.shape[0])
    pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = big[sy0:sy1, sx0:sx1]
    def to_scr(wx, wy):
        return (wx * k * f - x0, wy * k * f - y0)
    if grid:
        step = 100000 * k * f
        for gx in np.arange(-(x0 % step), mw, step):
            cv2.line(pad, (int(gx), 0), (int(gx), mh), (150, 150, 150), 1)
        for gy in np.arange(-(y0 % step), mh, step):
            cv2.line(pad, (0, int(gy)), (mw, int(gy)), (150, 150, 150), 1)
    if blue:
        p = to_scr(blue[0], blue[1]); cv2.circle(pad, (int(p[0]), int(p[1])), int(blue[2] * k * f), (255, 110, 40), 3, cv2.LINE_AA)
    if white:
        p = to_scr(white[0], white[1]); cv2.circle(pad, (int(p[0]), int(p[1])), int(white[2] * k * f), (255, 255, 255), 2, cv2.LINE_AA)
    u = size[1] / 1080
    if flight:
        a, b = np.array(to_scr(*flight[0])), np.array(to_scr(*flight[1]))
        d = (b - a) / np.linalg.norm(b - a)
        L = 3 * (mw + mh)
        t = -L
        if flight_ends:
            t, L = 0.0, float(np.linalg.norm(b - a))
        while t < L:
            p0, p1 = a + d * t, a + d * min(t + dash[0], L)
            cv2.line(pad, tuple(int(v) for v in p0), tuple(int(v) for v in p1), flight_color,
                     max(2, int(3 * u)), cv2.LINE_AA)
            t += dash[0] + dash[1]
        if flight_ends:
            r = int(7 * u)
            cv2.circle(pad, tuple(int(v) for v in a), r, (250, 250, 250), -1, cv2.LINE_AA)
            nrm = np.array([-d[1], d[0]])
            tip, back = b + d * 2 * r, b - d * r
            tri = np.array([tip, back + nrm * 1.6 * r, back - nrm * 1.6 * r]).astype(np.int32)
            cv2.fillPoly(pad, [tri], (250, 250, 250), cv2.LINE_AA)
    for kind, col, wx, wy in icons:
        x, y = to_scr(wx, wy)
        x, y = int(x), int(y)
        r = int(13 * u)
        if kind == "dot":
            cv2.circle(pad, (x, y), int(r * 0.95), col, -1, cv2.LINE_AA)
            continue
        # 실제 게임처럼: 팀 색 테두리 링 + 안쪽 어두운 바탕에 흰 숫자, 핑은 아래 뾰족한 꼬리(= 실제 위치)
        cy = int(y - 2.2 * r) if kind == "ping" else y
        if kind == "ping":
            tri = np.array([[x - int(0.7 * r), cy + int(0.6 * r)], [x + int(0.7 * r), cy + int(0.6 * r)], [x, y]], np.int32)
            cv2.fillConvexPoly(pad, tri, col, cv2.LINE_AA)
        cv2.circle(pad, (x, cy), r, col, -1, cv2.LINE_AA)
        cv2.circle(pad, (x, cy), int(r * 0.68), (40, 40, 40), -1, cv2.LINE_AA)
        cv2.putText(pad, "4", (x - int(5 * u), cy + int(5 * u)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * u,
                    (255, 255, 255), max(1, int(2 * u)), cv2.LINE_AA)
    cv2.putText(pad, "Pochinki", (300, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    if banner:
        org = (int(mw * 0.12), int(mh * 0.62))
        cv2.putText(pad, banner, org, cv2.FONT_HERSHEY_DUPLEX, 1.6 * u, (20, 20, 20), int(9 * u), cv2.LINE_AA)
        cv2.putText(pad, banner, org, cv2.FONT_HERSHEY_DUPLEX, 1.6 * u, (60, 225, 245), int(4 * u), cv2.LINE_AA)
    canvas[oy:oy + mh, ox:ox + mw] = pad
    cv2.rectangle(canvas, (20, 900), (300, 1060), (230, 230, 230), -1)   # HUD 흉내
    rng = np.random.default_rng(seed)
    canvas = np.clip(canvas.astype(int) + rng.normal(0, 3, canvas.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])[1], 1)
