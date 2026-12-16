"""실제 스크린샷으로 색 인식 범위를 확인하는 도구.

python scripts/calibrate.py 스크린샷.png
→ data/calib_white.png, data/calib_blue.png (인식된 픽셀 마스크)와
  인식한 원·아이콘(분홍 + = 원형, 분홍 ▼ = 물방울, 옆 글자 = 버튼 이름)을 그린 data/calib_result.png 저장
마스크에 원이 또렷하게 안 보이면 .env 의 ZB_WHITE_* / ZB_BLUE_* 값을 조정한다.
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
from zonebot.detect import _overlay_mask, detect, shrink  # noqa: E402
from zonebot import markers as mk  # noqa: E402

shot, _ = shrink(cv2.imread(sys.argv[1]))
Path("data").mkdir(exist_ok=True)
cv2.imwrite("data/calib_white.png", _overlay_mask(shot, "white", None))
cv2.imwrite("data/calib_blue.png", _overlay_mask(shot, "blue", None))
det = detect(shot, keep_ref=True)
print("맵:", det.map_key, "| 특징점 일치:", det.match_inliers, "| 메모:", det.notes)
vis = shot.copy()
for c, col in ((det.white, (0, 255, 0)), (det.blue, (0, 0, 255))):
    if c:
        print(f"원 중심=({c.x / 100:.0f}m, {c.y / 100:.0f}m) 반경={c.r / 100:.0f}m 원호={c.coverage:.0%}")
        cv2.circle(vis, (int(c.px[0]), int(c.px[1])), int(c.px[2]), col, 3)
found = mk.find_markers(shot, (), det.ref_warp) if det.map_key else []
for m in found:
    p = (int(m.px[0]), int(m.px[1]))
    cv2.drawMarker(vis, p, (255, 0, 255), cv2.MARKER_TRIANGLE_DOWN if m.pointed else cv2.MARKER_CROSS, 30, 3)
    cv2.putText(vis, m.label, (p[0] + 16, p[1] - 10), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 0, 255), 2)
    print(f"아이콘 {m.label}: {m.color}(색상값 {m.hue:.0f}) {m.shape_ko} 화면({p[0]},{p[1]}) 크기 {m.size:.0f}px")
if not found:
    print("아이콘을 못 찾음 → .env 의 ZB_MK_S_MIN(채도 하한) 을 낮춰 보세요 (기본 50)")
cv2.imwrite("data/calib_result.png", vis)
print("→ data/calib_*.png 확인")
