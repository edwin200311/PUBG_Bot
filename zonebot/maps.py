"""랭크 맵 정보.

- 텔레메트리 좌표 단위는 cm, 원점은 맵 좌상단 (x: 오른쪽, y: 아래쪽)
- 8x8km 맵의 좌표 범위는 0 ~ 816,000 cm
- 참고 지도 이미지는 PUBG 공식 api-assets 저장소의 Low_Res(819px) 이미지
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "maps"


@dataclass(frozen=True)
class MapInfo:
    key: str            # 내부 키 (erangel ...)
    ko: str             # 한글 이름
    telemetry: tuple    # 텔레메트리 mapName 후보
    size_cm: float      # 맵 한 변 길이 (cm)

    @property
    def image_path(self) -> Path:
        return ASSET_DIR / f"{self.key}.png"

    @property
    def image_notext_path(self) -> Path:
        return ASSET_DIR / f"{self.key}_notext.png"


MAPS: dict[str, MapInfo] = {
    "erangel": MapInfo("erangel", "에란겔", ("Baltic_Main", "Erangel_Main"), 816000.0),
    "miramar": MapInfo("miramar", "미라마", ("Desert_Main",), 816000.0),
    "taego":   MapInfo("taego", "태이고", ("Tiger_Main",), 816000.0),
    "rondo":   MapInfo("rondo", "론도", ("Neon_Main",), 816000.0),
}

TELEMETRY_TO_KEY = {t: m.key for m in MAPS.values() for t in m.telemetry}

ALIASES = {
    "에란겔": "erangel", "에란": "erangel", "erangel": "erangel", "baltic": "erangel",
    "미라마": "miramar", "미라": "miramar", "miramar": "miramar", "desert": "miramar",
    "태이고": "taego", "태고": "taego", "taego": "taego", "tiger": "taego",
    "론도": "rondo", "rondo": "rondo", "neon": "rondo",
}


def resolve(name: str | None) -> MapInfo | None:
    if not name:
        return None
    key = ALIASES.get(name.strip().lower()) or TELEMETRY_TO_KEY.get(name.strip())
    return MAPS.get(key) if key else None


@lru_cache(maxsize=8)
def load_image(key: str, notext: bool = False) -> np.ndarray:
    m = MAPS[key]
    path = m.image_notext_path if notext else m.image_path
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"지도 이미지가 없습니다: {path} (scripts/fetch_maps.py 실행)")
    return img


def world_to_px(key: str, x: float, y: float, img_size: int | None = None) -> tuple[float, float]:
    size = img_size or load_image(key).shape[1]
    s = size / MAPS[key].size_cm
    return x * s, y * s


def px_to_world(key: str, px: float, py: float, img_size: int | None = None) -> tuple[float, float]:
    size = img_size or load_image(key).shape[1]
    s = MAPS[key].size_cm / size
    return px * s, py * s
