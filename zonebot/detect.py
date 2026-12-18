"""스크린샷 → (맵, 흰 원, 파란 원) 인식.

1) 맵 위치 맞추기: SIFT 특징점으로 스크린샷과 공식 지도(819px)를 대조해
   닮음변환(이동+회전+확대)을 구한다. 확대/이동된 지도 화면도 처리된다.
2) 원 찾기: 색 마스크(흰색/파란색) - 공식 지도에 원래 있는 밝은 픽셀 제거
   → RANSAC 원 맞추기 (화면 밖으로 잘린 원호도 가능)
3) 화면 좌표 → 지도 픽셀 → 게임 좌표(cm)
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import maps

# 색 범위 (OpenCV HSV: H 0~180). 실제 스크린샷으로 보정 필요 → .env 로 덮어쓰기 가능
WHITE_V_MIN = int(os.environ.get("ZB_WHITE_V_MIN", 215))
WHITE_S_MAX = int(os.environ.get("ZB_WHITE_S_MAX", 45))
BLUE_H = tuple(int(v) for v in os.environ.get("ZB_BLUE_H", "95,130").split(","))
BLUE_S_MIN = int(os.environ.get("ZB_BLUE_S_MIN", 110))
BLUE_V_MIN = int(os.environ.get("ZB_BLUE_V_MIN", 110))


@dataclass
class Circle:
    x: float        # 게임 좌표 (cm)
    y: float
    r: float
    px: tuple = ()  # 스크린샷 픽셀 (cx, cy, r)
    inliers: int = 0
    coverage: float = 0.0   # 보이는 원호 비율 (0~1)


@dataclass
class Detection:
    map_key: str | None
    match_inliers: int = 0
    white: Circle | None = None
    blue: Circle | None = None
    transform: np.ndarray | None = None   # 스크린샷 px → 지도 px (2x3)
    notes: list = field(default_factory=list)
    ref_warp: np.ndarray | None = None    # 스크린샷 위치에 맞춘 공식 지도 (keep_ref=True 일 때)


# ---------------------------------------------------------------- 맵 맞추기
_ref_feats: dict = {}


FEATURE_DIR = maps.ASSET_DIR.parent / "features"
WORK_MAX = int(os.environ.get("ZB_WORK_MAX", 1920))   # 원 인식용 작업 해상도 (긴 변)
# 지도를 이만큼 확실히 맞추면 나머지 맵은 비교하지 않음 (속도)
EARLY_INLIERS = int(os.environ.get("ZB_EARLY_INLIERS", 40))
_matchers: dict = {}
_last_map: list = []

FEAT_MAX = int(os.environ.get("ZB_FEAT_MAX", 1000))   # 지도 대조용 특징점 해상도 (긴 변)
TILES = int(os.environ.get("ZB_SIFT_TILES", 3))       # 특징점 추출을 TILES x TILES 조각으로 (메모리 절약)


def _cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


# 특징점 추출·지도 대조를 CPU 코어 여러 개로 나눠서 (결과는 1개로 할 때와 완전히 같음).
# 코어가 1개뿐인 호스팅이면 자동으로 1 → 예전과 똑같이 순서대로.
PAR = max(1, min(int(os.environ.get("ZB_CV_THREADS", 2)), _cores()))
_pool = ThreadPoolExecutor(PAR, thread_name_prefix="cv") if PAR > 1 else None
_tls = threading.local()
# SIFT 조각을 동시에 돌리면 조각마다 약 15MB 가 더 든다 → 메모리 여유가 있을 때만 (ZB_PAR_SIFT=1)
PAR_SIFT = os.environ.get("ZB_PAR_SIFT", "0") == "1"
PAR_CIRCLE = os.environ.get("ZB_PAR_CIRCLE", "1") == "1"
PAR_MARK = os.environ.get("ZB_PAR_MARK", "1") == "1"
PAR_KNN = os.environ.get("ZB_PAR_KNN", "1") == "1"


def _pmap(fn, items):
    return list(_pool.map(fn, items)) if _pool and len(items) > 1 else [fn(x) for x in items]


def compute_ref_features(key: str, nfeatures: int = 6000):
    """공식 지도 특징점 계산 (메모리를 많이 씀 → scripts/build_features.py 로 미리 만들어 둠)."""
    img = maps.load_image(key)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)  # 819 → 1638
    kp, des = cv2.SIFT_create(nfeatures=nfeatures).detectAndCompute(g, None)
    pts = np.float32([k.pt for k in kp]) / 2.0  # 819px 기준 좌표
    return pts, np.clip(des, 0, 255).astype(np.uint8)


def _ref_features(key: str):
    if key not in _ref_feats:
        f = FEATURE_DIR / f"{key}.npz"
        if f.exists():
            d = np.load(f)
            pts, des = d["pts"], d["des"]
        else:
            pts, des = compute_ref_features(key)
        _ref_feats[key] = (pts.astype(np.float32), des.astype(np.float32))
    return _ref_feats[key]


def _prep_shot(img: np.ndarray, max_side: int = FEAT_MAX):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, s


def _sift_tiled(g: np.ndarray, grid: int = TILES, overlap: int = 40):
    """SIFT 를 조각별로 돌려 최대 메모리를 줄인다 (SIFT 는 내부에서 이미지를 2배로 키움).
    조각들은 코어 여러 개에서 동시에 (조각마다 결과가 정해져 있어 순서대로 할 때와 같음)."""
    h, w = g.shape
    nfeat = max(500, 4000 // (grid * grid))

    def job(ij):
        i, j = ij
        sift = getattr(_tls, "sift", None)
        if sift is None or getattr(_tls, "nfeat", None) != nfeat:
            sift = _tls.sift = cv2.SIFT_create(nfeatures=nfeat)
            _tls.nfeat = nfeat
        y0, y1 = i * h // grid, (i + 1) * h // grid
        x0, x1 = j * w // grid, (j + 1) * w // grid
        ya, xa = max(0, y0 - overlap), max(0, x0 - overlap)
        tile = np.ascontiguousarray(g[ya:min(h, y1 + overlap), xa:min(w, x1 + overlap)])
        kp, des = sift.detectAndCompute(tile, None)
        if des is None or not kp:      # 특징점이 없는 조각 (검은 화면 등)
            return None
        p = np.float32([k.pt for k in kp]) + np.float32([xa, ya])
        # 겹친 부분 중복 제거: 자기 조각 안의 점만 사용
        m = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)
        return p[m], des[m]

    tiles = [(i, j) for i in range(grid) for j in range(grid)]
    res = [r for r in (_pmap(job, tiles) if PAR_SIFT else map(job, tiles)) if r is not None]
    return [r[0] for r in res], [r[1] for r in res]


def _knn_good(matcher, des: np.ndarray, ratio: float = 0.8):
    """비율 검사를 통과한 (스크린샷 점 번호, 지도 점 번호). 질의를 나눠 코어 여러 개로 (결과 동일)."""
    parts = np.array_split(np.arange(len(des)), PAR) if (_pool and PAR_KNN) else [np.arange(len(des))]
    parts = [p for p in parts if len(p)]

    def job(idx):
        knn = matcher.knnMatch(des[idx[0]:idx[-1] + 1], k=2)
        off = int(idx[0])
        return [(m.queryIdx + off, m.trainIdx) for m, n in (q for q in knn if len(q) == 2)
                if m.distance < ratio * n.distance]

    return [g for part in _pmap(job, parts) for g in part]


def _plausible(M: np.ndarray, dst_inliers: np.ndarray) -> bool:
    """잘못 맞춘 변환 거르기: 배율이 말이 안 되거나, 맞춘 점들이 한 곳에 몰려 있으면 실패로 본다."""
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))   # 화면 px → 지도 px
    if not (0.02 <= scale <= 2.0):
        return False
    if len(dst_inliers) < 8:
        return False
    spread = float(np.sqrt(dst_inliers.var(axis=0).sum()))  # 지도 위에서 점들이 퍼진 정도 (px)
    return spread >= 8.0


def locate_map(shot: np.ndarray, candidates: list[str] | None = None):
    """→ (map_key, 2x3 변환(원본 스크린샷 px → 지도 px), inlier 수)"""
    # 게임 지도는 화면 가운데 정사각형 영역에 그려짐 → 양옆(범례, HUD)을 잘라
    # 같은 해상도 예산을 지도에 더 쓴다
    h, w = shot.shape[:2]
    if min(h, w) < 64:                     # 너무 작은 이미지
        return None, None, 0
    cw = min(w, int(h * 1.3))
    x0 = (w - cw) // 2
    small, s = _prep_shot(shot[:, x0:x0 + cw])
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    del small
    pts_list, des_list = _sift_tiled(g)
    del g
    if not des_list or sum(len(d) for d in des_list) < 10:
        return None, None, 0
    des = np.vstack(des_list)
    spts = np.vstack(pts_list) / s + np.float32([x0, 0])
    des = des.astype(np.float32)
    best = (None, None, 0)
    order = list(candidates or maps.MAPS)
    order.sort(key=lambda k: 0 if _last_map and k == _last_map[0] else 1)   # 직전에 맞춘 맵부터
    for key in order:
        rpts, _ = _ref_features(key)
        good = _knn_good(_matcher(key), des)
        if len(good) < 8:
            continue
        src = spts[[q for q, _ in good]]
        dst = rpts[[t for _, t in good]]
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=4.0, maxIters=5000, confidence=0.995)
        n = int(inl.sum()) if inl is not None else 0
        if M is None or not _plausible(M, dst[inl.ravel() == 1] if inl is not None else dst):
            continue
        if n > best[2]:
            best = (key, M, n)
        if n >= EARLY_INLIERS:          # 충분히 확실 → 다른 맵은 볼 필요 없음
            break
    if best[0]:
        _last_map[:] = [best[0]]
    return best


def _matcher(key: str):
    """맵별 FLANN 검색기. BF 전수 비교보다 몇 배 빠름.
    메모리를 아끼려고 가장 최근 맵 1개만 기억한다 (4개 다 들고 있으면 +50MB)."""
    if key not in _matchers:
        _matchers.clear()
        _, rdes = _ref_features(key)
        fm = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
        fm.add([rdes.astype(np.float32)])
        fm.train()
        _matchers[key] = fm
    return _matchers[key]


# ---------------------------------------------------------------- 원 찾기
def _fit_circle_ls(pts: np.ndarray):
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x * x + y * y
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return cx, cy, float(np.sqrt(max(c + cx * cx + cy * cy, 0)))


def ransac_circle(pts: np.ndarray, rmin: float, rmax: float, tol: float,
                  iters: int = 4000, seed: int = 0):
    if len(pts) < 30:
        return None
    rng = np.random.default_rng(seed)
    if len(pts) > 1500:   # 후보 원 채점은 일부 점으로 (최종 다듬기는 전체 점으로)
        pts_eval = pts[rng.choice(len(pts), 1500, replace=False)]
    else:
        pts_eval = pts
    idx = rng.integers(0, len(pts_eval), size=(iters, 3))
    p1, p2, p3 = pts_eval[idx[:, 0]], pts_eval[idx[:, 1]], pts_eval[idx[:, 2]]
    ax, ay = p1[:, 0], p1[:, 1]
    bx, by = p2[:, 0], p2[:, 1]
    cx_, cy_ = p3[:, 0], p3[:, 1]
    d = 2 * (ax * (by - cy_) + bx * (cy_ - ay) + cx_ * (ay - by))
    ok = np.abs(d) > 1e-6
    d = np.where(ok, d, 1)
    ux = ((ax**2 + ay**2) * (by - cy_) + (bx**2 + by**2) * (cy_ - ay) + (cx_**2 + cy_**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx_ - bx) + (bx**2 + by**2) * (ax - cx_) + (cx_**2 + cy_**2) * (bx - ax)) / d
    r = np.hypot(ax - ux, ay - uy)
    ok &= (r >= rmin) & (r <= rmax)
    # 세 점이 너무 가까우면 불안정 → 최소 간격
    ok &= (np.hypot(ax - bx, ay - by) > 15) & (np.hypot(bx - cx_, by - cy_) > 15) & (np.hypot(ax - cx_, ay - cy_) > 15)
    cand = np.nonzero(ok)[0]
    if len(cand) == 0:
        return None
    best_n, best = 0, None
    for chunk in np.array_split(cand, max(1, len(cand) // 150)):
        dist = np.abs(np.hypot(pts_eval[None, :, 0] - ux[chunk, None],
                               pts_eval[None, :, 1] - uy[chunk, None]) - r[chunk, None])
        cnt = (dist < tol).sum(axis=1)
        j = int(cnt.argmax())
        if cnt[j] > best_n:
            best_n, best = int(cnt[j]), chunk[j]
    if best is None:
        return None
    c = (ux[best], uy[best], r[best])
    # 최소제곱으로 다듬기 (2회)
    for t in (tol * 1.5, tol):
        inl = pts[np.abs(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) - c[2]) < t]
        if len(inl) >= 10:
            c = _fit_circle_ls(inl)
    inl = pts[np.abs(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) - c[2]) < tol]
    ang = np.arctan2(inl[:, 1] - c[1], inl[:, 0] - c[0])
    bins = np.unique(((ang + np.pi) / (2 * np.pi) * 72).astype(int).clip(0, 71))
    return c, len(inl), len(bins) / 72.0


def _overlay_mask(shot: np.ndarray, kind: str, ref_warp: np.ndarray | None) -> np.ndarray:
    hsv = cv2.cvtColor(shot, cv2.COLOR_BGR2HSV)
    if kind == "white":
        m = cv2.inRange(hsv, (0, 0, WHITE_V_MIN), (180, WHITE_S_MAX, 255))
    else:
        m = cv2.inRange(hsv, (BLUE_H[0], BLUE_S_MIN, BLUE_V_MIN), (BLUE_H[1], 255, 255))
    if ref_warp is not None:
        # 공식 지도에서도 원래 같은 색인 곳(도로, 글자, 바다 등)은 제외
        rh = cv2.cvtColor(ref_warp, cv2.COLOR_BGR2HSV)
        if kind == "white":
            rm = cv2.inRange(rh, (0, 0, WHITE_V_MIN - 40), (180, WHITE_S_MAX + 40, 255))
        else:
            rm = cv2.inRange(rh, (BLUE_H[0] - 5, BLUE_S_MIN - 40, BLUE_V_MIN - 40), (BLUE_H[1] + 5, 255, 255))
        rm = cv2.dilate(rm, np.ones((5, 5), np.uint8))
        m = cv2.bitwise_and(m, cv2.bitwise_not(rm))
    # 작은 덩어리(글자, 아이콘) 제거
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    w, h, area = st[:, 2], st[:, 3], st[:, 4]
    keep = (np.maximum(w, h) >= 25) & (area < 0.5 * w * h + 50)   # 길쭉하거나 굽은 선
    keep[0] = False
    return (keep.astype(np.uint8) * 255)[lab]          # uint8 그대로 (int64 임시 배열 방지)


def find_circle(shot: np.ndarray, kind: str, ref_warp: np.ndarray | None = None,
                exclude: tuple | None = None, mask: np.ndarray | None = None):
    h, w = shot.shape[:2]
    if mask is None:
        mask = _overlay_mask(shot, kind, ref_warp)
    if exclude is not None:  # 흰 원 위에 겹친 픽셀 제외 (파란 원 탐색 시)
        cv2.circle(mask, (int(exclude[0]), int(exclude[1])), int(exclude[2]), 0, 6)
    ys, xs = np.nonzero(mask)
    pts = np.c_[xs, ys].astype(np.float32)
    del mask
    tol = max(2.0, min(h, w) / 400)
    res = ransac_circle(pts, rmin=min(h, w) * 0.02, rmax=max(h, w) * 3, tol=tol)
    if res is None:
        return None
    c, n, cov = res
    # 원 둘레 중 화면에 보이는 부분 대비 inlier 비율로 신뢰도 판정
    if n < 60 or cov < 0.08:
        return None
    if c[2] < min(h, w) * 0.04:      # 다듬은 뒤 너무 작아진 원 = 아이콘 테두리 등
        return None
    # 화면 안에 보여야 할 둘레 중 실제로 선이 있는 비율이 너무 낮으면 우연히 맞은 원 (길·격자·글자 조각)
    ang = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    px, py = c[0] + c[2] * np.cos(ang), c[1] + c[2] * np.sin(ang)
    inb = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if ref_warp is not None and inb.any():     # 지도가 그려진 영역만 (양옆 검은 여백·UI 제외)
        ix, iy = px[inb].astype(int), py[inb].astype(int)
        inb[inb] = ref_warp[iy, ix].any(axis=1)
    visible = float(inb.mean())
    if visible > 0 and cov / visible < 0.2:
        return None
    return c, n, cov


def _to_world(key: str, M: np.ndarray, c) -> Circle:
    cx, cy, r = c
    p = M @ np.array([cx, cy, 1.0])
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    size = maps.load_image(key).shape[1]
    wx, wy = maps.px_to_world(key, p[0], p[1], size)
    wr = r * scale * maps.MAPS[key].size_cm / size
    return Circle(wx, wy, wr, (cx, cy, r))


def shrink(shot: np.ndarray, max_side: int = WORK_MAX) -> tuple[np.ndarray, float]:
    """큰 스크린샷(4K 등)을 작업 해상도로 줄인다. → (이미지, 배율)"""
    h, w = shot.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        shot = cv2.resize(shot, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return shot, s


def detect(shot: np.ndarray, map_key: str | None = None, keep_ref: bool = False) -> Detection:
    """shot 은 shrink() 를 거친 이미지라고 가정 (거치지 않아도 동작은 함)."""
    key, M, n = locate_map(shot, [map_key] if map_key else None)
    det = Detection(key, n)
    if key is None or n < 12:
        det.notes.append("지도를 인식하지 못했습니다. 전체 지도(M) 화면을 찍어 주세요.")
        return det
    det.transform = M
    Mi = cv2.invertAffineTransform(M)
    ref = maps.load_image(key)
    ref_warp = cv2.warpAffine(ref, Mi, (shot.shape[1], shot.shape[0]),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # 흰 원 마스크를 만든 뒤, 흰 원 RANSAC(메모리 적음)을 하는 동안 파란 원 마스크를 다른 코어에서
    # (마스크 두 개를 동시에 만들면 메모리가 겹쳐 커지므로 겹치지 않게)
    wmask = _overlay_mask(shot, "white", ref_warp)
    bfut = _pool.submit(_overlay_mask, shot, "blue", ref_warp) if (_pool and PAR_CIRCLE) else None
    wres = find_circle(shot, "white", ref_warp, mask=wmask)
    del wmask
    if wres:
        det.white = _to_world(key, M, wres[0])
        det.white.inliers, det.white.coverage = wres[1], wres[2]
    else:
        det.notes.append("흰 원(다음 자기장)을 찾지 못했습니다.")
    bres = find_circle(shot, "blue", ref_warp, exclude=det.white.px if det.white else None,
                       mask=bfut.result() if bfut else None)
    if keep_ref:
        det.ref_warp = ref_warp
    del ref_warp
    if bres and det.white is not None:
        # 파란 자기장(현재)은 흰 원(다음)보다 작을 수 없다
        cx, cy, r = bres[0]
        if r < det.white.px[2] * 0.98:
            bres = None
    if bres:
        det.blue = _to_world(key, M, bres[0])
        det.blue.inliers, det.blue.coverage = bres[1], bres[2]
    return det
