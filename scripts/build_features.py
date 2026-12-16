"""공식 지도 특징점을 미리 계산해 assets/features/*.npz 로 저장.

봇 실행 중에 계산하면 메모리를 수백 MB 쓰기 때문에, PC에서 한 번만 만들어 함께 업로드한다.
지도 이미지(assets/maps)를 바꿨다면 다시 실행할 것.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zonebot import maps  # noqa: E402
from zonebot.detect import FEATURE_DIR, compute_ref_features  # noqa: E402

FEATURE_DIR.mkdir(parents=True, exist_ok=True)
for key in maps.MAPS:
    pts, des = compute_ref_features(key)
    np.savez_compressed(FEATURE_DIR / f"{key}.npz", pts=pts, des=des)
    print(key, len(pts), "개 특징점")
