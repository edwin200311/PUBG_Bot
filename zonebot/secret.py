"""비밀의 방 위치 (맵별).

좌표 파일: assets/secret_rooms.json (환경 변수 ZB_SECRET_ROOMS 로 바꿀 수 있음)
  {"erangel": [{"x": 5123, "y": 1234}, ...], "miramar": [...], ...}
  name 을 빼면 가까운 지명으로 '포친키 남동쪽 650m' 처럼 자동으로 붙는다.
  기본 좌표 출처: LootLizard / adzpm·pubg-map / ziphow·pubg-map-toolkit (모두 MIT, 커뮤니티 표시)
  x, y 단위는 m (지도 왼쪽 위가 0, 오른쪽·아래로 커짐, 끝이 8160m)
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from . import maps, towns

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "assets" / "secret_rooms.json"


@dataclass
class Room:
    no: int          # 맵 안 번호 (1부터)
    name: str
    x: float         # cm (텔레메트리 좌표와 같은 단위)
    y: float


def path() -> Path:
    return Path(os.environ.get("ZB_SECRET_ROOMS") or DEFAULT_PATH)


def load(p: Path | None = None) -> dict[str, list[Room]]:
    p = p or path()
    out: dict[str, list[Room]] = {k: [] for k in maps.MAPS}
    if not p.exists():
        return out
    data = json.loads(p.read_text(encoding="utf-8"))
    for key, rows in data.items():
        m = None if key.startswith("_") else maps.resolve(key)
        if not m or not isinstance(rows, list):
            continue
        for i, r in enumerate(rows, 1):
            x, y = float(r["x"]) * 100, float(r["y"]) * 100
            name = r.get("name") or towns.describe(m.key, x, y) or f"비밀의 방 {i}"
            out[m.key].append(Room(i, str(name), x, y))
    return out


def rooms(map_key: str) -> list[Room]:
    return load().get(map_key, [])


def nearest(map_key: str, x: float, y: float, k: int = 3) -> list[tuple[Room, float]]:
    """(방, 거리 m) 가까운 순."""
    rs = [(r, math.hypot(r.x - x, r.y - y) / 100) for r in rooms(map_key)]
    return sorted(rs, key=lambda t: t[1])[:k]
