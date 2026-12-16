"""호스팅용 시작 파일: python main.py  → 디스코드 봇 실행."""
import logging
import os

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from zonebot.bot import run  # noqa: E402

if __name__ == "__main__":
    run()
