import asyncio
import threading
import time

from zonebot import bot


def test_one_at_a_time_and_queue_limit(monkeypatch):
    running, peak, sent = 0, 0, []
    lock = threading.Lock()

    def fake_run(image, map_key, *args):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.2)
        with lock:
            running -= 1

        class R:
            image_png = None
            text = "ok"
            icons = []
        return R()

    monkeypatch.setattr(bot, "_run", fake_run)
    monkeypatch.setattr(bot, "MAX_QUEUE", 3)

    async def send(content=None, files=None):
        sent.append(content)

    async def main():
        await asyncio.gather(*(bot._analyze_and_reply(send, b"", None) for _ in range(5)))

    asyncio.run(main())
    assert peak == 1                       # 동시에 1건만 분석
    assert sent.count("ok") == 3           # 대기열 3건 처리
    assert sum("잠시 후" in s for s in sent) == 2   # 넘친 2건은 안내


def test_error_and_timeout_reply(monkeypatch):
    """분석이 실패하거나 너무 오래 걸려도 '생각 중…'에 멈추지 않고 안내를 보낸다."""
    sent = []

    async def send(content=None, files=None):
        sent.append(content)

    def boom(*a):
        raise RuntimeError("x")

    def slow(*a):
        time.sleep(0.5)

    monkeypatch.setattr(bot, "_run", boom)
    asyncio.run(bot._analyze_and_reply(send, b"", None))
    monkeypatch.setattr(bot, "_run", slow)
    monkeypatch.setattr(bot, "TIMEOUT", 0.1)
    asyncio.run(bot._analyze_and_reply(send, b"", None))
    assert "오류" in sent[0] and "초 안에" in sent[1]
    assert bot._pending == 0
