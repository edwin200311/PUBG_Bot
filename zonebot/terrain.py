"""자리 종류 판별: 🏠 건물 / ⛰️ 능선 / 📐 단차 / 🌾 야지.

- 건물: PUBG 공식 고해상도 지도(1m/px)에서 건물 지붕 색을 뽑아 만든 마스크 (assets/buildings/<맵>.png, 4m/px)
  → scripts/build_buildings.py 로 다시 만들 수 있음
- 높이: 수집한 경기 텔레메트리의 플레이어 위치 높이(z)를 10m 칸마다 모아 '가장 낮은 값'(= 땅 높이)을 쓴다.
  (data/terrain/<맵>.npz, 수집할 때 자동으로 쌓임. 예전 경기는 `python -m zonebot terrain` 으로 채움)
  공식 높이 지도가 없어서, 프로·랭커가 실제로 밟은 땅의 높이로 지형을 짐작하는 방식.
"""
from __future__ import annotations

import math
import os
import threading
import warnings
from pathlib import Path

import cv2
import numpy as np

from . import maps

ROOT = Path(__file__).resolve().parent.parent
BUILDINGS_DIR = ROOT / "assets" / "buildings"
TERRAIN_DIR = Path(os.environ.get("ZB_TERRAIN_DIR", "data/terrain"))

CELL_CM = 1000                                                    # 높이 칸 = 10m
BUILDING_NEAR_M = float(os.environ.get("ZB_BUILDING_NEAR_M", 12))  # 이 안에 건물이 있으면 '건물 자리'
RIDGE_M = float(os.environ.get("ZB_RIDGE_M", 6))      # 주변(30~120m)보다 이만큼 높으면 능선
STEP_M = float(os.environ.get("ZB_STEP_M", 5))        # 반경 20m 안 높이 차가 이만큼이면 단차
MIN_HITS = 2                                          # 칸당 최소 기록 수 (튀는 값 방지)

KIND_KO = {"building": "🏠 건물", "ridge": "⛰️ 능선", "step": "📐 단차", "open": "🌾 야지", "terrain": "🌲 지형"}

_lock = threading.Lock()
_bcache: dict[str, np.ndarray] = {}
_hcache: dict[str, tuple[float, np.ndarray | None]] = {}


# ------------------------------------------------------------------ 건물
def building_mask(map_key: str) -> np.ndarray | None:
    """건물 근처(BUILDING_NEAR_M 안)면 1 인 마스크 (4m/px). 마지막 맵 하나만 메모리에 둔다 (~4MB)."""
    with _lock:
        if map_key in _bcache:
            return _bcache[map_key]
        p = BUILDINGS_DIR / f"{map_key}.png"
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
        if m is not None:
            px_m = maps.MAPS[map_key].size_cm / 100 / m.shape[1]
            r = max(1, int(round(BUILDING_NEAR_M / px_m)))
            m = cv2.dilate((m > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
        _bcache.clear()
        _bcache[map_key] = m
        return m


def near_building(map_key: str, xs, ys) -> np.ndarray:
    """월드 좌표(cm) 배열 → 건물 근처 여부 배열. 마스크가 없으면 모두 False."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    m = building_mask(map_key)
    if m is None:
        return np.zeros(xs.shape, bool)
    s = m.shape[1] / maps.MAPS[map_key].size_cm
    i = np.clip((ys * s).astype(int), 0, m.shape[0] - 1)
    j = np.clip((xs * s).astype(int), 0, m.shape[1] - 1)
    return m[i, j] > 0


# ------------------------------------------------------------------ 높이 (텔레메트리)
def grid_n(map_key: str) -> int:
    return int(math.ceil(maps.MAPS[map_key].size_cm / CELL_CM))


def heights_from_events(events: list[dict], map_key: str):
    """텔레메트리 → (칸 번호, 그 칸의 가장 낮은 z(cm), 기록 수). 비행기·낙하산 중 위치는 뺀다."""
    n = grid_n(map_key)
    xs, ys, zs = [], [], []
    # 낙하산 중에는 위치 기록에 탈것 정보가 없어서, 착지(LogParachuteLanding) 전 위치는 모두 뺀다
    has_landing = any(e.get("_T") == "LogParachuteLanding" for e in events)
    landed: set = set()
    for e in events:
        T = e.get("_T")
        if T == "LogParachuteLanding":
            landed.add((e.get("character") or {}).get("accountId"))
            continue
        if T != "LogPlayerPosition":
            continue
        if has_landing and (e.get("character") or {}).get("accountId") not in landed:
            continue
        v = e.get("vehicle") or {}
        vt = str(v.get("vehicleType") or "") + str(v.get("vehicleId") or "")
        if "Aircraft" in vt or "Parachute" in vt:
            continue
        loc = (e.get("character") or {}).get("location") or {}
        if "z" not in loc:
            continue
        xs.append(loc.get("x", 0))
        ys.append(loc.get("y", 0))
        zs.append(loc["z"])
    if not zs:
        return np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.int64)
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    z = np.asarray(zs, np.float32)
    ok = (x >= 0) & (y >= 0) & (x < n * CELL_CM) & (y < n * CELL_CM)
    idx = (y[ok] // CELL_CM).astype(np.int64) * n + (x[ok] // CELL_CM).astype(np.int64)
    z = z[ok]
    order = np.lexsort((z, idx))          # 칸별로 가장 낮은 값이 앞에 오게
    idx, z = idx[order], z[order]
    first = np.r_[True, idx[1:] != idx[:-1]]
    cnt = np.diff(np.r_[np.flatnonzero(first), len(idx)])
    return idx[first], z[first], cnt.astype(np.int64)


class HeightStore:
    """맵별 높이 칸 (가장 낮은 z, 기록 수). 수집할 때 경기마다 합쳐서 data/terrain/<맵>.npz 로 저장."""

    def __init__(self, folder: Path | str | None = None):
        self.folder = Path(folder) if folder is not None else TERRAIN_DIR
        self.grids: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.dirty: set[str] = set()

    def _grid(self, map_key: str):
        if map_key not in self.grids:
            n = grid_n(map_key)
            p = self.folder / f"{map_key}.npz"
            if p.exists():
                d = np.load(p)
                z = d["zmin_dm"].astype(np.float32).ravel() * 10
                z[d["cnt"].ravel() == 0] = np.inf
                self.grids[map_key] = (z, d["cnt"].astype(np.int64).ravel())
            else:
                self.grids[map_key] = (np.full(n * n, np.inf, np.float32), np.zeros(n * n, np.int64))
        return self.grids[map_key]

    # 이미 높이를 넣은 경기 (두 번 받지 않게)
    def _done(self) -> set[str]:
        if not hasattr(self, "_done_ids"):
            p = self.folder / "matches.txt"
            self._done_ids = set(p.read_text().split()) if p.exists() else set()
            self._new_ids: list[str] = []
        return self._done_ids

    def is_done(self, match_id: str) -> bool:
        return match_id in self._done()

    def mark_done(self, match_id: str):
        if match_id not in self._done():
            self._done_ids.add(match_id)
            self._new_ids.append(match_id)

    def add(self, map_key: str, idx, zmin, cnt):
        if len(idx) == 0:
            return
        z, c = self._grid(map_key)
        np.minimum.at(z, idx, zmin)
        np.add.at(c, idx, cnt)
        self.dirty.add(map_key)

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        for k in list(self.dirty):
            z, c = self.grids[k]
            n = grid_n(k)
            zd = np.where(np.isfinite(z), np.round(z / 10), 0).astype(np.int16).reshape(n, n)
            tmp = self.folder / f"{k}.tmp.npz"
            np.savez_compressed(tmp, zmin_dm=zd, cnt=np.minimum(c, 65535).astype(np.uint16).reshape(n, n))
            os.replace(tmp, self.folder / f"{k}.npz")
            with _lock:
                _hcache.pop(k, None)
        self.dirty.clear()
        if getattr(self, "_new_ids", None):
            with open(self.folder / "matches.txt", "a") as f:
                f.write("\n".join(self._new_ids) + "\n")
            self._new_ids = []

    def coverage(self, map_key: str) -> float:
        _, c = self._grid(map_key)
        return float((c >= MIN_HITS).mean())


def height_m(map_key: str) -> np.ndarray | None:
    """땅 높이(m) 격자 (기록이 모자란 칸은 nan). 파일이 바뀌면 다시 읽는다."""
    p = TERRAIN_DIR / f"{map_key}.npz"
    if not p.exists():
        return None
    mt = p.stat().st_mtime
    with _lock:
        hit = _hcache.get(map_key)
        if hit and hit[0] == mt:
            return hit[1]
    d = np.load(p)
    h = d["zmin_dm"].astype(np.float32) / 10
    h[d["cnt"] < MIN_HITS] = np.nan
    with _lock:
        _hcache.clear()
        _hcache[map_key] = (mt, h)
    return h


SPIKE_M = 40.0        # 주변 땅보다 이만큼 튀는 칸은 잘못된 기록 (낙하산·맵 밑으로 떨어짐 등)
Z_RANGE_M = (-60.0, 450.0)   # 랭크 맵 땅 높이가 있을 수 없는 범위


def _drop_spikes(h: np.ndarray) -> np.ndarray:
    """튀는 높이 칸 제거. 예전 버전으로 모은 높이에는 낙하산 중 높이가 섞여 있어서 (수백 m 위)
    주변 5x5 칸의 중앙값보다 SPIKE_M 이상 위·아래인 칸을 지운다 (진짜 절벽은 20m 안에 40m 넘게 안 바뀜)."""
    h = h.copy()
    h[(h < Z_RANGE_M[0]) | (h > Z_RANGE_M[1])] = np.nan
    H, W = h.shape
    for _ in range(2):
        pad = np.pad(h, 2, constant_values=np.nan)
        win = np.stack([pad[dy:dy + H, dx:dx + W] for dy in range(5) for dx in range(5)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # 빈 칸만 있는 창
            med = np.nanmedian(win, axis=0)
        del win
        bad = np.isfinite(h) & np.isfinite(med) & (np.abs(h - med) > SPIKE_M)
        if not bad.any():
            break
        h[bad] = np.nan
    return h


# ------------------------------------------------------------------ 판별
def classify(map_key: str, x: float, y: float, building: bool | None = None) -> tuple[str, str]:
    """→ (종류 키, 설명). 종류: building / ridge / step / open / terrain(높이 정보 없음).
    building: 이미 건물 자리인지 알면 넘긴다 (None 이면 이 점 근처에 건물이 있는지로 판단)."""
    if building is None:
        building = bool(near_building(map_key, [x], [y])[0])
    if building:
        return "building", ""
    h = height_m(map_key)
    if h is None:
        return "terrain", ""
    n = h.shape[0]
    ci, cj = int(y // CELL_CM), int(x // CELL_CM)
    if not (0 <= ci < n and 0 <= cj < n):
        return "terrain", ""

    # 이 자리 주변(반경 ~140m)만 잘라 튀는 값을 지운다 (맵 전체를 하면 메모리가 수백 MB)
    R = 14
    y0, x0 = max(ci - R, 0), max(cj - R, 0)
    h = _drop_spikes(h[y0:ci + R + 1, x0:cj + R + 1])
    ci, cj = ci - y0, cj - x0

    def win(r):
        return h[max(ci - r, 0):ci + r + 1, max(cj - r, 0):cj + r + 1]

    core = win(1)                                   # 반경 ~15m
    if np.isfinite(core).sum() < 2:
        return "terrain", ""
    h0 = float(np.nanmedian(core))
    near = win(2)                                   # 반경 ~20m
    relief = float(np.nanmax(near) - np.nanmin(near)) if np.isfinite(near).sum() >= 6 else 0.0
    big = win(12)                                   # 반경 ~120m
    yy, xx = np.mgrid[:big.shape[0], :big.shape[1]]
    oy, ox = ci - max(ci - 12, 0), cj - max(cj - 12, 0)   # big 안에서 이 칸 위치
    d = np.hypot(yy - oy, xx - ox)
    ring = big[(d >= 3) & (d <= 12)]
    ring = ring[np.isfinite(ring)]
    if len(ring) >= 8:
        tpi = h0 - float(np.median(ring))
        if tpi >= RIDGE_M:
            return "ridge", f"주변보다 {tpi:,.0f}m 높음"
    if relief >= STEP_M:
        return "step", f"20m 안 높이 차 {relief:,.0f}m"
    if len(ring) >= 8:
        return "open", ""
    return "terrain", ""


def kind_ko(kind: str) -> str:
    return KIND_KO.get(kind, "")
