"""호스팅용 시작 파일: python main.py  → 디스코드 봇 실행."""
import logging
import os
import sys

# 메모리 조각화 줄이기 (256MB 호스팅용): 4MB 넘는 큰 배열은 쓰고 나면 바로 OS 에 돌려주도록 설정하고 한 번 다시 시작
# (128KB 로 낮추면 메모리는 비슷하지만 배열을 만들 때마다 OS 를 거쳐 분석이 약 0.15초 느려짐)
_MALLOC = {"MALLOC_ARENA_MAX": "1", "MALLOC_TRIM_THRESHOLD_": "131072", "MALLOC_MMAP_THRESHOLD_": "4194304"}
if any(os.environ.get(k) != v for k, v in _MALLOC.items()) and sys.platform.startswith("linux"):
    os.environ.update(_MALLOC)
    os.execv(sys.executable, [sys.executable] + sys.argv)

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# 아이콘 인식 설정을 바꿔 놓았으면 시작할 때 보여 줌 (인식이 안 될 때 확인용)
_MK_DEFAULT = {"ZB_MK_S_MIN": 50, "ZB_MK_V_MIN": 100, "ZB_MK_SIZE_MIN": 14, "ZB_MK_SIZE_MAX": 80,
               "ZB_MK_ICON_S": 125, "ZB_MK_TIP": 1.25, "ZB_MK_TIP_SOLID": 1.45,
               "ZB_MK_PALE_S": 99, "ZB_MK_PALE_V": 200}


def _same(k, v):
    try:
        return float(v) == _MK_DEFAULT.get(k)
    except ValueError:
        return False


_mk = {k: v for k, v in os.environ.items() if k.startswith("ZB_MK_") and v.strip() and not _same(k, v)}
if _mk:
    logging.getLogger("zonebot").warning("아이콘 인식 설정이 기본값에서 바뀌어 있음: %s", _mk)

# GitHub 에 올린 최신 코드로 자동 업데이트 (ZB_UPDATE_REPO 를 넣었을 때만). data/ 와 .env 는 안 건드림
from zonebot.updater import update_and_restart  # noqa: E402

update_and_restart()

# 자리 종류(능선·단차) 판별에 쓰는 파일이 있는지 (없으면 꿀자리 옆에 '🌲 지형'으로만 나옴)
from zonebot import terrain as _t  # noqa: E402

_have = [k for k in ("erangel", "miramar", "rondo", "taego") if (_t.TERRAIN_DIR / f"{k}.npz").exists()]
logging.getLogger("zonebot").info("지형 높이 파일 (%s): %s", _t.TERRAIN_DIR.resolve(),
                                  ", ".join(_have) if _have else "없음 → 능선·단차 구분 안 됨")

from zonebot.bot import run  # noqa: E402

if __name__ == "__main__":
    run()
