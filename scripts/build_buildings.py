"""PUBG 공식 고해상도 지도(1m/px, 맵당 약 100MB)에서 건물 마스크(assets/buildings/<맵>.png, 4m/px)를 만든다.

지도가 업데이트돼 건물 위치가 바뀌었을 때만 PC 에서 한 번 실행하면 된다 (봇 서버에서는 실행할 필요 없음).
    python scripts/build_buildings.py
건물 지붕은 지도에서 연노랑(색상 21~33, 채도 40~115, 밝기 175 이상)으로 그려져 있어 그 색만 뽑는다.
"""
from pathlib import Path
import tempfile

import cv2
import numpy as np
import requests

BASE = "https://media.githubusercontent.com/media/pubg/api-assets/master/Assets/Maps/"
NAMES = {"erangel": "Erangel", "miramar": "Miramar", "taego": "Taego", "rondo": "Rondo"}
OUT = Path(__file__).resolve().parent.parent / "assets" / "buildings"
OUT_PX = 2048


def building_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (21, 40, 175), (33, 115, 255))
    del hsv
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))    # 가는 선(경기장 점선 등) 제거
    _, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    w, h, a = st[:, 2], st[:, 3], st[:, 4]
    ok = (a >= 16) & (np.maximum(w, h) <= 12 * np.minimum(w, h) + 4)    # 너무 작거나 실처럼 긴 것 제외
    ok[0] = False
    return ok[lab]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for key, name in NAMES.items():
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "map.png"
            with requests.get(BASE + name + "_Main_No_Text_High_Res.png", stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(p, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            img = cv2.imread(str(p))
        keep = building_mask(img)
        s = img.shape[0] // OUT_PX
        small = keep[:OUT_PX * s, :OUT_PX * s].reshape(OUT_PX, s, OUT_PX, s).max(axis=(1, 3))
        cv2.imwrite(str(OUT / f"{key}.png"), small.astype(np.uint8) * 255, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        print("ok", key, f"건물 {small.mean() * 100:.2f}%")


if __name__ == "__main__":
    main()
