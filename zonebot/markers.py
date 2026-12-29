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
import threading
import os
from dataclasses import dataclass

import cv2
import numpy as np

from . import maps
from . import detect as _det
from .detect import _pmap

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
PALE_S_MAX = int(os.environ.get("ZB_MK_PALE_S", 99))    # 채도 이하 + 밝기 이상이면 지붕으로 보고 제외 (0 = 끔)
PALE_V_MIN = int(os.environ.get("ZB_MK_PALE_V", 200))
SIZE_MIN = float(os.environ.get("ZB_MK_SIZE_MIN", 14))   # FHD(1080p) 기준 아이콘 크기 px
SIZE_MAX = float(os.environ.get("ZB_MK_SIZE_MAX", 80))
MAX_ICONS = 12

# 팀 번호 → 색 (기본 색 설정: 1 노랑, 2 주황, 3 파랑, 4 초록). 색약 모드를 쓰면 .env 에서 바꾼다
# '청록/초록' 처럼 / 로 여러 색을 같은 번호로 볼 수 있다 (실제 게임 4번은 민트색이라 청록으로 보임)
TEAM_COLORS = [c.strip() for c in os.environ.get("ZB_TEAM_COLORS", "노랑,주황,파랑,청록/초록").split(",") if c.strip()]
# 아이콘 색은 진하다(채도 중앙값 170~210). 지도의 노란 건물 지붕(80~110)과 구별하는 기준
ICON_S_MED = int(os.environ.get("ZB_MK_ICON_S", 125))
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
        for i, names in enumerate(TEAM_COLORS, 1):
            for name in names.split("/"):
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


# 핑 판정: 꼬리 끝이 머리 중심에서 반지름의 이 배수 이상 아래에 있으면 뾰족(핑).
# 안에 숫자·그림이 있는 아이콘(링)은 작게 찍힌 대기실 핑도 잡도록 느슨하게,
# 속이 꽉 찬 덩어리(전체 지도의 플레이어 점 등)는 가장자리 잡티를 꼬리로 착각하지 않게 엄격하게.
TIP_RATIO = float(os.environ.get("ZB_MK_TIP", 1.25))
TIP_RATIO_SOLID = float(os.environ.get("ZB_MK_TIP_SOLID", 1.45))


def _icon_from(filled: np.ndarray, x0: int, y0: int, head=None, tip: float = TIP_RATIO_SOLID):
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
        # 꼬리 끝 폭 = 끝부분 줄들의 평균 폭 (압축 잡티로 떨어진 점 하나가 폭을 넓히지 않게)
        rows = ty - ys[bottom].min() + 1
        width_bottom = bottom.sum() / max(rows, 1)
        tx = float(xs[bottom].mean())
        # 핑은 좌우 대칭: 꼬리 끝이 머리 중심 바로 아래 (마우스 커서처럼 비스듬한 화살표는 제외)
        ratio = (ty - cy) / r
        # 꼬리가 확실히 길면(1.5배 이상) JPEG 번짐으로 끝이 조금 뭉툭해도 핑으로 인정
        pointed = (ratio >= tip and (width_bottom <= 0.7 * r or (ratio >= 1.5 and width_bottom <= 0.9 * r))
                   and abs(tx - cx) <= 0.4 * r)
        if pointed:
            return True, (x0 + tx, y0 + float(ty) + 0.5)
    return False, (x0 + float(cx), y0 + float(cy))


# 전체 화면 스크린샷에서 지도 위에 겹쳐 있는 게임 UI 영역 (화면 비율 기준: x0, y0, x1, y1)
# 팀원 체력 목록(번호 색), 블루칩·차량 정보, 킬 로그, 지도 버튼 등 — 여기 있는 색 아이콘은 지도 아이콘이 아님
HUD_ZONES = [
    (0.00, 0.80, 0.17, 1.00),   # 왼쪽 아래: 팀원 체력·번호
    (0.82, 0.75, 1.00, 1.00),   # 오른쪽 아래: 블루칩·탈것·남은 시간
    (0.78, 0.00, 1.00, 0.13),   # 오른쪽 위: 킬·생존 수, 킬 로그
    (0.00, 0.00, 1.00, 0.035),  # 맨 위: 네트워크 표시
    (0.30, 0.00, 0.72, 0.075),  # 위 가운데: 맵/매치 로그/미션 탭
    (0.38, 0.88, 0.82, 1.00),   # 아래 가운데: 지도 버튼·진행 막대
]


def hud_rects(shape) -> list[tuple[int, int, int, int]]:
    """전체 화면(가로가 긴) 스크린샷일 때만 UI 영역 픽셀 좌표. 잘라 낸 사진이면 위치를 알 수 없어 빈 목록."""
    h, w = shape[:2]
    if w / h < 1.55:
        return []
    return [(int(a * w), int(b * h), int(c * w), int(d * h)) for a, b, c, d in HUD_ZONES]


def _extra_ratio(filled: np.ndarray, heads, pointed) -> float:
    """머리 원(1.4r)과 핑 꼬리 영역 밖에 있는 픽셀 비율."""
    ys, xs = np.nonzero(filled)
    if len(xs) == 0:
        return 1.0
    ok = np.zeros(len(xs), bool)
    for (cx, cy, r), pt in zip(heads, pointed):
        ok |= np.hypot(xs - cx, ys - cy) <= 1.4 * r + 1.5
        if pt:
            ok |= (np.abs(xs - cx) <= 1.0 * r + 1) & (ys > cy) & (ys <= cy + 2.8 * r + 2)
    return float((~ok).mean())


def _text_rows(stats, smin: float) -> list[tuple]:
    """같은 높이에 비슷한 크기 덩어리가 촘촘히 4개 이상 이어지면 글자 줄로 보고 그 영역을 돌려준다.
    (x 순으로 정렬한 뒤 이어지는 덩어리를 numpy 로 한 번에 찾는다 — 예전 이중 반복문과 결과 같음)"""
    st = np.asarray(stats, float).reshape(-1, 5)
    st = st[(np.maximum(st[:, 2], st[:, 3]) >= smin * 0.5) & (st[:, 3] <= smin * 6)]
    if len(st) == 0:
        return []
    st = st[np.lexsort((st[:, 3], st[:, 2], st[:, 1], st[:, 0]))]      # 튜플 정렬과 같은 순서
    X, Y, W, Hh = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
    CY = Y + Hh / 2
    n = len(st)
    used = np.zeros(n, bool)
    reach = 1.2 * smin * 6
    rows = []
    # 이어질 짝이 하나도 없는 덩어리(대부분)는 미리 걸러 반복을 줄인다
    idx = np.arange(n)
    end = np.searchsorted(X, X + W + reach, side="right")
    K = int(max(1, min((end - idx).max(), 400)))
    has_next = np.zeros(n, bool)
    for off in range(1, K):
        j = idx + off
        v = j < end
        if not v.any():
            break
        i_, j_ = idx[v], j[v]
        hh = np.maximum(Hh[i_], Hh[j_])
        r = Hh[j_] / Hh[i_]
        ok = (np.abs(CY[j_] - CY[i_]) < 0.4 * hh) & (r > 0.5) & (r < 2.0) & (X[j_] - (X[i_] + W[i_]) < 1.2 * hh)
        has_next[i_[ok]] = True
    for i in np.flatnonzero(has_next):
        if used[i]:
            continue
        chain, last = [i], i
        p = i + 1
        while p < n:
            lx1 = X[last] + W[last]
            end = int(np.searchsorted(X, lx1 + reach, side="right"))     # 이 뒤는 x 가 너무 멀다
            if end <= p:
                break
            j = np.arange(p, end)
            hh = np.maximum(Hh[last], Hh[j])
            ok = (~used[j]) & (np.abs(CY[j] - CY[last]) < 0.4 * hh) & (Hh[j] / Hh[last] > 0.5) \
                & (Hh[j] / Hh[last] < 2.0) & (X[j] - lx1 < 1.2 * hh)
            hit = np.flatnonzero(ok)
            if len(hit) == 0:
                break
            last = int(j[hit[0]])
            chain.append(last)
            p = last + 1
        if len(chain) < 2:
            continue                                  # 혼자인 덩어리는 글자 줄이 될 수 없음
        c = np.array(chain)
        wide = bool((W[c] > 1.8 * Hh[c]).any())     # 여러 글자가 붙은 가로로 긴 덩어리
        if len(c) < 4 and not wide:
            continue                                  # 아래 두 조건 모두 불가능 → 계산 생략 (결과 같음)
        x0, x1 = X[c].min(), (X[c] + W[c]).max()
        hmed = float(np.median(Hh[c]))
        if (len(c) >= 4 and x1 - x0 >= 5 * hmed) or (len(c) >= 2 and wide and x1 - x0 >= 3.5 * hmed):
            used[c] = True
            y0, y1 = Y[c].min(), (Y[c] + Hh[c]).max()
            pad = 2.0 * hmed   # 줄 끝의 '!' 처럼 떨어진 글자까지
            rows.append((x0 - pad, y0 - 4, x1 + pad, y1 + 4))
    return rows


def _is_square(filled: np.ndarray, w: int, h: int) -> bool:
    """네모 표시인지: 네 모서리 중 3곳 이상이 꽉 차 있으면 네모 (동그라미·핑은 모서리가 비어 있음)."""
    if not (0.8 <= w / max(h, 1) <= 1.25) or min(w, h) < 6:
        return False
    k = max(2, int(round(0.22 * min(w, h))))
    corners = (filled[:k, :k], filled[:k, -k:], filled[-k:, :k], filled[-k:, -k:])
    return sum(float(c.mean()) >= 0.7 for c in corners) >= 3

# 1차 라벨을 2차에서 다시 쓰려고 보관할 최대 메모리 (MB). 빨라지는 폭에 비해 메모리가 커서 기본은 끔
LABEL_CACHE_MB = float(os.environ.get("ZB_LABEL_CACHE_MB", 0))


def find_markers(shot: np.ndarray, exclude_rings=(), ref_warp: np.ndarray | None = None) -> list[Marker]:
    # 메모리 절약: 전부 uint8(1바이트) 그대로 OpenCV 연산으로 처리 (int16 전체 배열을 만들지 않음)
    hsv = cv2.cvtColor(shot, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m8 = cv2.inRange(hsv, (0, S_MIN, V_MIN), (255, 255, 255))
    # 연하고 밝은 색 = 건물 지붕(미라마의 연노랑 건물 등). 아이콘은 진해서(채도 150↑) 빠지지 않고,
    # 지붕에 붙어 있던 핑이 지붕과 한 덩어리로 합쳐지는 것을 막는다.
    if PALE_S_MAX > 0:
        m8 = cv2.subtract(m8, cv2.inRange(hsv, (0, 0, PALE_V_MIN), (255, PALE_S_MAX, 255)))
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

    k = shot.shape[0] / 1080.0
    ksz = max(3, int(round(5 * k)) | 1)
    # 속도: 후보 픽셀이 있는 네모 영역만 계산 (지도 밖 UI·여백은 이미 0 → 결과는 완전히 같음).
    # 메울 때(close) 경계 영향이 없도록 커널 크기만큼 여유를 둔다.
    bx, by, bw, bh = cv2.boundingRect(m8)
    if bw == 0 or bh == 0:
        return []
    pad = ksz + 2
    ox, oy = max(bx - pad, 0), max(by - pad, 0)
    ex, ey = min(bx + bw + pad, shot.shape[1]), min(by + bh + pad, shot.shape[0])
    m8 = np.ascontiguousarray(m8[oy:ey, ox:ex])
    hsv = hsv[oy:ey, ox:ex]
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if rh is not None:
        rh = rh[oy:ey, ox:ex]
    # 자기장 원 선은 지우지 않는다: 아이콘이 선 위에 그려지므로 지우면 아이콘이 잘린다.
    # (흰 선은 채도가 낮아 애초에 안 잡히고, 파란 선 조각은 아래 모양 검사에서 걸러짐)

    smin, smax = SIZE_MIN * k, SIZE_MAX * k
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    H8 = np.ascontiguousarray(H)
    luts = [((_hue_dist(np.arange(256), c) <= 12) * 255).astype(np.uint8) for c in range(0, 180, 10)]

    def window(ci):
        m = cv2.bitwise_and(m8, cv2.LUT(H8, luts[ci]))       # 표 찾기로 빠르게
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)

    # 1차: 덩어리 크기만 모아서 화면 안내 글자 줄을 찾는다.
    # 아이콘 후보가 있는 색의 라벨은 2차에서 다시 쓰려고 보관 (메모리 한도 안에서만)
    lab_budget = [LABEL_CACHE_MB * 1024 * 1024]
    lock = threading.Lock()

    def pass1(ci):
        win = window(ci)
        if not cv2.hasNonZero(win):           # 이 색은 화면에 없음 → 건너뜀
            return False, None, None
        n, lab, st, _ = cv2.connectedComponentsWithStats(win, 8)
        del win
        sub = st[1:]
        side = np.maximum(sub[:, 2], sub[:, 3])
        cand = bool(((side >= smin) & (sub[:, 4] >= 0.25 * smin * smin) & (side <= smax * 2.2)).any())
        keep = (side >= smin * 0.5) & (sub[:, 3] <= smin * 6)   # 잡티는 미리 버림
        cache = None
        if cand:
            with lock:
                if lab.nbytes <= lab_budget[0]:
                    lab_budget[0] -= lab.nbytes
                    cache = (lab, st)
        return cand, sub[keep].copy(), cache

    # 색 창 18개는 서로 독립 → 코어 여러 개로 (결과는 순서대로 할 때와 같음)
    res1 = _pmap(pass1, list(range(len(luts)))) if _det.PAR_MARK else [pass1(i) for i in range(len(luts))]
    has_cand = [r[0] for r in res1]
    stats_all = [r[1] for r in res1 if r[1] is not None]
    cached = {ci: r[2] for ci, r in enumerate(res1) if r[2] is not None}
    del res1
    hud = [(a - ox, b - oy, c - ox, d - oy) for a, b, c, d in hud_rects(shot.shape)]
    text_boxes = _text_rows(np.vstack(stats_all) if stats_all else np.zeros((0, 5), int), smin)
    del stats_all

    found = []   # (면적, 색상, 뾰족, 위치, 크기, bbox)
    for ci, c in enumerate(range(0, 180, 10)):
        if not has_cand[ci]:
            continue                             # 아이콘 크기 덩어리가 없는 색 → 2차 계산 생략 (속도)
        if ci in cached:
            lab, st = cached.pop(ci)
        else:
            n, lab, st, _ = cv2.connectedComponentsWithStats(window(ci), 8)
        big = np.nonzero((np.maximum(st[:, 2], st[:, 3]) >= smin) & (st[:, 4] >= 0.25 * smin * smin))[0]
        for i in big[big > 0]:
            x, y, w, h, area = st[i]
            cx, cy = x + w / 2, y + h / 2
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in text_boxes):
                continue                         # 화면 안내 글자 ("주의하세요! 레드존이…")
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in hud):
                continue                         # 게임 UI (팀원 체력 번호, 블루칩 등)
            if max(w, h) < smin or area < 0.25 * smin * smin:
                continue
            if max(w, h) > smax * 2.2:          # 자기장 색칠·바다 등 큰 영역
                continue
            comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            hue = _circ_mean_hue(H[y:y + h, x:x + w][comp > 0].astype(np.int16))
            if _hue_dist(np.array(hue), c) > 7:  # 이 색상 창의 '주인'일 때만 (중복 방지)
                continue
            if max(w, h) > 3.0 * max(min(w, h), 1):
                continue                         # 가로로 긴 덩어리 = 채팅·이름 글자
            if np.median(S[y:y + h, x:x + w][comp > 0]) < ICON_S_MED:
                continue                         # 연한 색 = 건물 지붕 등 지도 무늬 (아이콘은 진함)
            filled = _fill_holes(comp)
            if _is_square(filled, w, h):
                continue                         # 네모 표시(번호 붙은 보라 네모 등) — 팀 아이콘은 동그라미
            # 아이콘다움 ①: 테두리 링 안에 숫자·그림(다른 색)이 있거나, 아래가 뾰족해야 함
            raw = (m8[y:y + h, x:x + w] > 0) & (_hue_dist(H[y:y + h, x:x + w].astype(np.int16), c) <= 12)
            interior = float((filled.astype(bool) & ~raw).sum()) / max(filled.sum(), 1)
            heads = _split_heads(filled)
            if not heads:
                continue
            tip = TIP_RATIO if interior >= 0.12 else TIP_RATIO_SOLID
            shapes = [_icon_from(filled, x, y, hd, tip) for hd in heads]
            # 아이콘다움 ③: 동그란 머리(+핑 꼬리) 밖으로 삐져나온 부분이 많으면 아이콘이 아님 (호수, 글자, 건물)
            if _extra_ratio(filled, heads, [sp[0] for sp in shapes]) > 0.15:
                continue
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
                found.append((int(area) / len(heads), hue, pointed, (p[0] + ox, p[1] + oy), 2.0 * hd[2],
                              (x + ox, y + oy, w, h)))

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
    if len(round_) == 1:
        return round_[0]
    # 같은 번호 아이콘들이 서로 겹칠 만큼 붙어 있으면(내 아이콘 위에 핑을 찍은 경우 등) 어느 쪽이든
    # 위치가 거의 같으므로, 가장 큰 아이콘(플레이어 아이콘이 핑보다 큼)을 내 위치로 쓴다.
    pool = round_ or cand
    if len(pool) > 1:
        reach = 1.6 * max(m.size for m in pool)
        if all(math.hypot(a.px[0] - b.px[0], a.px[1] - b.px[1]) <= reach for a in pool for b in pool):
            return max(pool, key=lambda m: m.size)
    return None


def pick_target(markers: list[Marker], my_color: str | None) -> Marker | None:
    """/낙하 목적지: 핑(뾰족한 아이콘)만. 내 번호의 핑이 하나면 그것, 번호를 모르면 화면에 핑이 하나뿐일 때만.
    플레이어 아이콘(동그란 것)은 내 위치라 목적지로 자동 선택하지 않는다 (필요하면 버튼으로 직접 고름)."""
    pings = [m for m in markers if m.pointed]
    if my_color:
        n = TEAM_COLORS.index(my_color) + 1 if my_color in TEAM_COLORS else None
        mine = [m for m in pings if (m.team == n if n else m.color == my_color)]
        if len(mine) == 1:
            return mine[0]
        if mine:
            return None
    return pings[0] if len(pings) == 1 else None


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
