"""PUBG 공식 api-assets 저장소에서 랭크 맵 지도(Low_Res 819px)를 내려받는다."""
from pathlib import Path

import requests

BASE = "https://raw.githubusercontent.com/pubg/api-assets/master/Assets/Maps/"
OUT = Path(__file__).resolve().parent.parent / "assets" / "maps"
NAMES = {"erangel": "Erangel", "miramar": "Miramar", "taego": "Taego", "rondo": "Rondo"}

OUT.mkdir(parents=True, exist_ok=True)
for key, name in NAMES.items():
    for suffix, src in (("", "_Main_Low_Res.png"), ("_notext", "_Main_No_Text_Low_Res.png")):
        r = requests.get(BASE + name + src, timeout=60)
        r.raise_for_status()
        (OUT / f"{key}{suffix}.png").write_bytes(r.content)
        print("ok", key + suffix)
