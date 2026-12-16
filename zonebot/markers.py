"""지도 위 아이콘 인식 (플레이어 / 핑) + 거리·방위 계산.

실제 PUBG 지도 아이콘의 특징 (실제 스크린샷 기준):
  - 팀 슬롯 색의 '테두리 링' + 안쪽은 숫자/그림 (속이 꽉 찬 단색이 아님)
  - 색은 생각보다 연하다 (채도 70~130 정도)
  - 색약 모드에 따라 팀 색 자체가 바뀐다
그래서 색을 미리 정해 두지 않고,
  ① 공식 지도와 비교해 '원래 지도에는 없는 진한 색 픽셀'(= 화면 위에 얹힌 것)을 찾고
  ② 색상별로 덩어리를 나눈 뒤 아이콘 크기만 남긴다 (자기장 색칠 영역처럼 큰 것은 제외)
  ③ 같은 색 아이콘 두 개가 겹치면 거리 변환으로 머리 부분을 나눈다
어떤 아이콘이 '나'인지는 팀 번호(1~4번, 번호마다 정해진 색)로 고르고, 애매하면 봇이 버튼으로 물어본다.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

from . import maps

# 색 이름표 (OpenCV 색상값 H: 0~180). 색약 모드 색까지 넓게 포함
PALETTE = [
    ("빨강", 0), ("주황", 13), ("노랑", 26), ("연두", 40), ("초록", 62),
    ("청록", 85), ("하늘", 98), ("파랑", 112), ("보라", 135), ("분홍", 160),
]
COLOR_NAMES = [n for n, _ in PALETTE]
COLOR_ALIASES = {"yellow": "노랑", "orange": "주황", "green": "초록", "blue": "파랑", "red": "빨강",
                 "purple": "보라", "pink": "분홍", "cyan": "하늘", "teal": "청록", "lime": "연두",
                 "노란색": "노랑", "주황색": "주황", "초록색": "초록", "파란색": "파랑", "빨간색": "빨강",
                 "보라색": "보라", "분홍색": "분홍", "하늘색": "하늘", "청록색": "청록", "연두색": "연두",
                 "민트": "초록", "핑크": "분홍"}

S_MIN = int(os.environ.get("ZB_MK_S_MIN", 50))
V_MIN = int(os.environ.get("ZB_MK_V_MIN", 100))
SIZE_MIN = float(os.environ.get("ZB_MK_SIZE_MIN", 14))   # FHD(1080p) 기준 아이콘 크기 px
SIZE_MAX = float(os.environ.get("ZB_MK_SIZE_MAX", 80))
MAX_ICONS = 12

# 팀 번호 → 색 (기본 색 설정: 1 노랑, 2 주황, 3 파랑, 4 초록). 색약 모드를 쓰면 .env 에서 바꾼다
TEAM_COLORS = [c.strip() for c in os.environ.get("ZB_TEAM_COLORS", "노랑,주황,파랑,초록").split(",") if c.strip()]
_PAL = dict(PALETTE)
TEAM_HUE_TOL = 12      # 팀 색과 이만큼(색상값) 이내면 그 번호로 본다

RUN_MPS = 6.3        # 달리기 속도 (대략)
CAR_MPS = 60 / 3.6   # 차량 평균 60km/h 가정 (지형 고려한 대략값)


@dataclass
class Marker:
    label: str          # A, B, C ...
    color: str          # 색 이름 (PALETTE)
    hue: float
    pointed: bool       # 아래가 뾰족한 물방울 모양인지
    px: tuple           # 스크린샷 위치 (물방울이면 뾰족한 끝)
    size: float         # 아이콘 크기 px
    x: float = 0.0      # 게임 좌표 (cm)
    y: float = 0.0

    @property
    def shape_ko(self) -> str:
        return "물방울" if self.pointed else "원형"

    @property
    def team(self) -> int | None:
        """색이 팀 색과 가까우면 그 번호(1~4), 아니면 None."""
        best = None
        for i, name in enumerate(TEAM_COLORS, 1):
            if name in _PAL:
                d = abs(((self.hue - _PAL[name] + 90) % 180) - 90)
                if d <= TEAM_HUE_TOL and (best is None or d < best[1]):
                    best = (i, d)
        return best[0] if best else None

    @property
    def who(self) -> str:
        """'1번' (팀 색) 또는 '분홍' (팀 색이 아닐 때)."""
        t = self.team
        return f"{t}번" if t else self.color

    @property
    def kind_ko(self) -> str:
        return "핑" if self.pointed else "플레이어"

    @property
    def kind(self) -> str:   # 이전 버전 호환
        return "ping" if self.pointed else "player"


def normalize_color(c: str | None) -> str | None:
    """'노랑', 'yellow', '노란색' → '노랑'. 팀 번호('1', '1번')면 그 번호의 팀 색."""
    if not c:
        return None
    c = str(c).strip().lower()
    n = c.rstrip("번")
    if n.isdigit() and 1 <= int(n) <= len(TEAM_COLORS):
        return TEAM_COLORS[int(n) - 1]
    c = COLOR_ALIASES.get(c, c)
    return c if c in COLOR_NAMES else None


def color_name(h: float) -> str:
    return min(PALETTE, key=lambda p: abs(((h - p[1] + 90) % 180) - 90))[0]


def _hue_dist(a, b):
    return np.abs(((a - b + 90) % 180) - 90)


def _circ_mean_hue(h: np.ndarray) -> float:
    ang = h.astype(np.float64) * (2 * np.pi / 180)
    return float((math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180)


def _fill_holes(comp: np.ndarray) -> np.ndarray:
    pad = cv2.copyMakeBorder(comp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, 0)
    ff = pad.copy()
    mask = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 1)
    return comp | (ff == 0)[1:-1, 1:-1].astype(np.uint8)


def _split_heads(filled: np.ndarray) -> list[tuple[float, float, float]]:
    """덩어리 → 아이콘 머리(동그란 부분) 목록 [(cx, cy, r)].
    아이콘 하나면 1개, 같은 색 아이콘 두 개가 겹쳐 있으면 2개가 나온다 (꼬리는 가늘어서 머리로 안 잡힘)."""
    dt = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    rmax = float(dt.max())
    if rmax <= 0:
        return []
    peaks = []
    cand = np.argwhere(dt >= 0.75 * rmax)
    order = np.argsort(-dt[cand[:, 0], cand[:, 1]])
    for yy, xx in cand[order]:
        if all(math.hypot(xx - px, yy - py) > 1.3 * rmax for px, py, _ in peaks):
            peaks.append((float(xx), float(yy), float(dt[yy, xx])))
        if len(peaks) >= 4:
            break
    return peaks


def _icon_from(filled: np.ndarray, x0: int, y0: int, head=None):
    """덩어리의 한 머리(cx, cy, r) → (뾰족한지, 위치px). 뾰족하면 위치 = 꼬리 끝."""
    ys, xs = np.nonzero(filled)
    if head is None:
        heads = _split_heads(filled)
        if not heads:
            return False, (x0 + float(xs.mean()), y0 + float(ys.mean()))
        head = heads[0]
    cx, cy, r = head
    near = np.hypot(xs - cx, ys - cy) <= 3.0 * r          # 이 머리에 속한 픽셀만
    xs, ys = xs[near], ys[near]
    below = ys > cy + 0.6 * r
    band = np.abs(xs - cx) <= 0.9 * r
    tip_cand = below & band
    if tip_cand.any():
        ty = ys[tip_cand].max()
        bottom = tip_cand & (ys >= ty - max(2, 0.25 * r))
        width_bottom = xs[bottom].max() - xs[bottom].min() + 1
        pointed = (ty - cy) >= 1.45 * r and width_bottom <= 0.7 * r
        if pointed:
            return True, (x0 + float(xs[bottom].mean()), y0 + float(ty) + 0.5)
    return False, (x0 + float(cx), y0 + float(cy))


def _text_rows(stats, smin: float) -> list[tuple]:
    """같은 높이에 비슷한 크기 덩어리가 촘촘히 4개 이상 이어지면 글자 줄로 보고 그 영역을 돌려준다."""
    comps = [(float(x), float(y), float(w), float(h)) for x, y, w, h, a in stats
             if max(w, h) >= smin * 0.5 and h <= smin * 6]
    comps.sort()
    used, rows = set(), []
    for i, a in enumerate(comps):
        if i in used:
            continue
        chain, last = [i], a
        for j in range(i + 1, len(comps)):
            b = comps[j]
            if b[0] - (last[0] + last[2]) > 1.2 * smin * 6:   # x 순 정렬 → 더 볼 필요 없음
                break
            if j in used:
                continue
            hh = max(last[3], b[3])
            if (abs((b[1] + b[3] / 2) - (last[1] + last[3] / 2)) < 0.4 * hh and 0.5 < b[3] / last[3] < 2.0
                    and b[0] - (last[0] + last[2]) < 1.2 * hh):
                chain.append(j)
                last = b
        xs = [comps[k] for k in chain]
        x0, x1 = min(c[0] for c in xs), max(c[0] + c[2] for c in xs)
        hmed = float(np.median([c[3] for c in xs]))
        if len(chain) >= 4 and x1 - x0 >= 5 * hmed:
            used |= set(chain)
            y0 = min(c[1] for c in xs); y1 = max(c[1] + c[3] for c in xs)
            pad = 2.0 * hmed   # 줄 끝의 '!' 처럼 떨어진 글자까지
            rows.append((x0 - pad, y0 - 4, x1 + pad, y1 + 4))
    return rows


def find_markers(shot: np.ndarray, exclude_rings=(), ref_warp: np.ndarray | None = None) -> list[Marker]:
    # 메모리 절약: 전부 uint8(1바이트) 그대로 OpenCV 연산으로 처리 (int16 전체 배열을 만들지 않음)
    hsv = cv2.cvtColor(shot, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m8 = cv2.inRange(hsv, (0, S_MIN, V_MIN), (255, 255, 255))
    rh = None
    if ref_warp is not None:
        # 공식 지도에는 없는 것 = 화면에 얹힌 아이콘·표시 (색이 다르거나, 훨씬 진하거나 밝음)
        rh = cv2.cvtColor(cv2.GaussianBlur(ref_warp, (7, 7), 0), cv2.COLOR_BGR2HSV)
        hd = cv2.absdiff(np.ascontiguousarray(H), np.ascontiguousarray(rh[..., 0]))
        hd = cv2.min(hd, cv2.subtract(np.full_like(hd, 180), hd))          # 색상은 원형(0=180)
        diff = cv2.compare(hd, 12, cv2.CMP_GT)
        del hd
        diff |= cv2.compare(cv2.subtract(np.ascontiguousarray(S), np.ascontiguousarray(rh[..., 1])), 35, cv2.CMP_GT)
        diff |= cv2.compare(cv2.subtract(np.ascontiguousarray(V), np.ascontiguousarray(rh[..., 2])), 60, cv2.CMP_GT)
        m8 &= diff
        del diff
        inside = cv2.compare(cv2.cvtColor(ref_warp, cv2.COLOR_BGR2GRAY), 0, cv2.CMP_GT)  # 지도 바깥(검은 여백, UI) 제외
        m8 &= inside
        del inside
    m8[:, :6] = 0
    m8[:, -6:] = 0                            # 화면 가장자리 잡음
    # 자기장 원 선은 지우지 않는다: 아이콘이 선 위에 그려지므로 지우면 아이콘이 잘린다.
    # (흰 선은 채도가 낮아 애초에 안 잡히고, 파란 선 조각은 아래 모양 검사에서 걸러짐)

    k = shot.shape[0] / 1080.0
    smin, smax = SIZE_MIN * k, SIZE_MAX * k
    ksz = max(3, int(round(5 * k)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    H8 = np.ascontiguousarray(H)
    luts = [((_hue_dist(np.arange(256), c) <= 12) * 255).astype(np.uint8) for c in range(0, 180, 10)]

    def window(ci):
        m = cv2.bitwise_and(m8, cv2.LUT(H8, luts[ci]))       # 표 찾기로 빠르게
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)

    # 1차: 덩어리 크기만 모아서 화면 안내 글자 줄을 찾는다 (라벨 그림은 버려서 메모리 절약)
    stats_all = []
    for ci in range(len(luts)):
        n, _, st, _ = cv2.connectedComponentsWithStats(window(ci), 8)
        st = st[1:]
        keep = (np.maximum(st[:, 2], st[:, 3]) >= smin * 0.5) & (st[:, 3] <= smin * 6)   # 잡티는 미리 버림
        stats_all.append(st[keep].copy())
        del st
    text_boxes = _text_rows(np.vstack(stats_all) if stats_all else np.zeros((0, 5), int), smin)
    del stats_all

    found = []   # (면적, 색상, 뾰족, 위치, 크기, bbox)
    for ci, c in enumerate(range(0, 180, 10)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(window(ci), 8)
        big = np.nonzero((np.maximum(st[:, 2], st[:, 3]) >= smin) & (st[:, 4] >= 0.25 * smin * smin))[0]
        for i in big[big > 0]:
            x, y, w, h, area = st[i]
            cx, cy = x + w / 2, y + h / 2
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in text_boxes):
                continue                         # 화면 안내 글자 ("주의하세요! 레드존이…")
            if max(w, h) < smin or area < 0.25 * smin * smin:
                continue
            if max(w, h) > smax * 2.2:          # 자기장 색칠·바다 등 큰 영역
                continue
            comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            hue = _circ_mean_hue(H[y:y + h, x:x + w][comp > 0].astype(np.int16))
            if _hue_dist(np.array(hue), c) > 7:  # 이 색상 창의 '주인'일 때만 (중복 방지)
                continue
            filled = _fill_holes(comp)
            # 아이콘다움 ①: 테두리 링 안에 숫자·그림(다른 색)이 있거나, 아래가 뾰족해야 함
            raw = (m8[y:y + h, x:x + w] > 0) & (_hue_dist(H[y:y + h, x:x + w].astype(np.int16), c) <= 12)
            interior = float((filled.astype(bool) & ~raw).sum()) / max(filled.sum(), 1)
            heads = _split_heads(filled)
            if not heads:
                continue
            shapes = [_icon_from(filled, x, y, hd) for hd in heads]
            if interior < 0.12 and not any(sp[0] for sp in shapes):
                # 꽉 찬 덩어리: 동그란 원판(전체 지도에서 보이는 플레이어 점)만 인정.
                # 자기장 색칠 조각, 마우스 커서(삼각형) 등은 제외
                fill = float(filled.sum()) / (math.pi * (max(w, h) / 2.0) ** 2)
                if not (0.8 <= w / max(h, 1) <= 1.25 and fill >= 0.8 and max(w, h) <= smax * 0.75):
                    continue
            # 아이콘다움 ②: 덩어리 전체가 공식 지도와 확실히 달라야 함 (해안선 경계 잡음 제거)
            if rh is not None:
                sel = comp > 0
                cr = rh[y:y + h, x:x + w].astype(np.int16)
                cs = hsv[y:y + h, x:x + w].astype(np.int16)
                d_h = np.median(_hue_dist(cs[..., 0][sel], cr[..., 0][sel]))
                d_s = np.median((cs[..., 1] - cr[..., 1])[sel])
                d_v = np.median((cs[..., 2] - cr[..., 2])[sel])
                if d_h < 15 and d_s < 30 and d_v < 45:
                    continue
            for hd, (pointed, p) in zip(heads, shapes):
                # 머리가 너무 작거나 덩어리에 비해 작으면 아이콘이 아님 (자기장 색 경계 조각, 선 등)
                if hd[2] < smin * 0.4 or hd[2] < 0.15 * max(w, h):
                    continue
                found.append((int(area) / len(heads), hue, pointed, p, 2.0 * hd[2], (x, y, w, h)))

    # 같은 아이콘이 여러 번 잡힌 것 정리 (가까우면 큰 것만)
    found.sort(key=lambda f: -f[0])
    keep = []
    for f in found:
        if all(math.hypot(f[3][0] - g[3][0], f[3][1] - g[3][1]) > 0.5 * max(f[4], g[4]) or
               _hue_dist(np.array(f[1]), g[1]) > 15 for g in keep):
            keep.append(f)
    keep = keep[:MAX_ICONS]
    keep.sort(key=lambda f: (f[3][1], f[3][0]))       # 위→아래 순서로 A, B, C ...
    return [Marker(chr(65 + i), color_name(f[1]), f[1], f[2], f[3], f[4]) for i, f in enumerate(keep)]


def attach_world(markers: list[Marker], map_key: str, M: np.ndarray):
    size = maps.load_image(map_key).shape[1]
    for mk in markers:
        p = M @ np.array([mk.px[0], mk.px[1], 1.0])
        mk.x, mk.y = maps.px_to_world(map_key, p[0], p[1], size)


def pick_me(markers: list[Marker], my_color: str | None) -> Marker | None:
    """내 번호(또는 색)와 같은 아이콘이 하나뿐이면 그것. 여러 개면 플레이어(원형) 하나를,
    그래도 애매하면 None → 버튼으로 선택."""
    if not my_color:
        return None
    if my_color in TEAM_COLORS:
        n = TEAM_COLORS.index(my_color) + 1
        cand = [m for m in markers if m.team == n]
    else:
        cand = [m for m in markers if m.color == my_color]
    if len(cand) == 1:
        return cand[0]
    round_ = [m for m in cand if not m.pointed]
    return round_[0] if len(round_) == 1 else None


# ------------------------------------------------------------ 계산
def dist_m(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1]) / 100.0


def bearing(a, b) -> int:
    """게임 나침반 방위 (북=0°, 시계 방향). 텔레메트리 y 는 남쪽이 +."""
    return int(round(math.degrees(math.atan2(b[0] - a[0], -(b[1] - a[1]))) % 360))


def bearing_ko(deg: int) -> str:
    names = ["북", "북동", "동", "남동", "남", "남서", "서", "북서"]
    return names[int(((deg + 22.5) % 360) // 45)]


def zone_gap_m(p, circle) -> float:
    """원 가장자리까지 거리(m). 양수면 원 밖(들어가야 할 거리), 음수면 안쪽 여유."""
    return (math.hypot(p[0] - circle.x, p[1] - circle.y) - circle.r) / 100.0


def travel(m: float) -> str:
    """이동 시간 (항상 초 단위). 🏃 달리기 · 🚗 차량."""
    return f"🏃 {m / RUN_MPS:,.0f}초 · 🚗 {m / CAR_MPS:,.0f}초"
