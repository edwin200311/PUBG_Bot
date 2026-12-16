"""실제 스크린샷으로 색 인식 범위를 확인하는 도구.

python scripts/calibrate.py 스크린샷.png
→ data/calib_white.png, data/calib_blue.png (인식된 픽셀 마스크)와 결과 원을 그린 data/calib_result.png 저장
마스크에 원이 또렷하게 안 보이면 .env 의 ZB_WHITE_* / ZB_BLUE_* 값을 조정한다.
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from zonebot.detect import _overlay_mask, detect  # noqa: E402

shot = cv2.imread(sys.argv[1])
Path("data").mkdir(exist_ok=True)
cv2.imwrite("data/calib_white.png", _overlay_mask(shot, "white", None))
cv2.imwrite("data/calib_blue.png", _overlay_mask(shot, "blue", None))
det = detect(shot)
print("맵:", det.map_key, "| 특징점 일치:", det.match_inliers, "| 메모:", det.notes)
vis = shot.copy()
for c, col in ((det.white, (0, 255, 0)), (det.blue, (0, 0, 255))):
    if c:
        print(f"원 중심=({c.x / 100:.0f}m, {c.y / 100:.0f}m) 반경={c.r / 100:.0f}m 원호={c.coverage:.0%}")
        cv2.circle(vis, (int(c.px[0]), int(c.px[1])), int(c.px[2]), col, 3)
cv2.imwrite("data/calib_result.png", vis)
print("→ data/calib_*.png 확인")
