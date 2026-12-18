"""고정 차량 생성 위치 (매 판 100% 생성되는 자리만).

좌표 파일: assets/vehicles.json (환경 변수 ZB_VEHICLES 로 바꿀 수 있음)
  {"erangel": [{"x": 1234.5, "y": 2345.6, "kind": "land", "group": "Esports 1", "types": ["Dacia"]}, ...]}
  x, y 단위는 m (지도 왼쪽 위가 0). kind: land(차) / water(보트) / air(글라이더)
  출처: adzpm/pubg-map (MIT) — 게임 파일 덤프 기반. 'Esports' 그룹은 대회 설정 기준 고정 생성.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import maps, towns

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "assets" / "vehicles.json"

TYPE_KO = {
    "Dacia": "다시아", "Uaz": "UAZ", "Mirado": "미라도", "Pickup": "픽업트럭", "Blanc": "블랑",
    "Pony Coupe": "포니 쿠페", "Coupe RB": "쿠페 RB", "Buggy": "버기", "Motorbike": "오토바이",
    "Boat PG117": "보트", "Aquarail": "아쿠아레일", "Motorglider": "글라이더", "Porter": "포터",
    "MiniBus": "미니버스", "Pico Bus": "피코버스", "ATV": "ATV", "Dirt Bike": "산악 오토바이",
}
KIND_KO = {"land": "차량", "water": "보트", "air": "글라이더"}


@dataclass
class Vehicle:
    no: int
    x: float          # cm
    y: float
    kind: str         # land / water / air
    types: tuple

    @property
    def name(self) -> str:
        """'다시아' / '블랑·다시아' (둘 중 하나가 나오는 자리)"""
        return "·".join(TYPE_KO.get(t, t) for t in self.types) or KIND_KO.get(self.kind, "차량")


def path() -> Path:
    return Path(os.environ.get("ZB_VEHICLES") or DEFAULT_PATH)


@lru_cache(maxsize=4)
def _load(p: str) -> dict[str, list[Vehicle]]:
    out: dict[str, list[Vehicle]] = {k: [] for k in maps.MAPS}
    fp = Path(p)
    if not fp.exists():
        return out
    data = json.loads(fp.read_text(encoding="utf-8"))
    for key, rows in data.items():
        m = None if key.startswith("_") else maps.resolve(key)
        if not m or not isinstance(rows, list):
            continue
        for r in rows:
            out[m.key].append(Vehicle(len(out[m.key]) + 1, float(r["x"]) * 100, float(r["y"]) * 100,
                                      r.get("kind", "land"), tuple(r.get("types", ()))))
    return out


def all_(map_key: str, kind: str | None = "land") -> list[Vehicle]:
    return [v for v in _load(str(path())).get(map_key, []) if kind is None or v.kind == kind]


def nearest(map_key: str, x: float, y: float, k: int = 3, kind: str | None = "land") -> list[tuple[Vehicle, float]]:
    """(차량, 거리 m) 가까운 순."""
    vs = [(v, math.hypot(v.x - x, v.y - y) / 100) for v in all_(map_key, kind)]
    return sorted(vs, key=lambda t: t[1])[:k]


def where(map_key: str, v: Vehicle) -> str:
    """'포친키 남동쪽 650m' 같은 위치 설명."""
    return towns.describe(map_key, v.x, v.y) or ""
