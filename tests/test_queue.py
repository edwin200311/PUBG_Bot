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


def test_waiting_notice(monkeypatch):
    """앞에 분석 중인 요청이 있으면 대기 안내를 보내고, 차례가 되면 바꾸고, 결과가 나오면 지운다."""
    log = []

    class Msg:
        def __init__(self, c):
            self.c = c

        async def edit(self, content=None):
            log.append(("edit", content))

        async def delete(self):
            log.append(("delete", self.c[:5]))

    async def send(content=None, files=None, view=None):
        log.append(("send", content))
        return Msg(content)

    def fake_run(*a):
        time.sleep(0.2)

        class R:
            image_png = None
            text = "ok"
            icons = []
        return R()

    monkeypatch.setattr(bot, "_run", fake_run)
    monkeypatch.setattr(bot, "MAX_QUEUE", 3)

    async def main():
        monkeypatch.setattr(bot, "_slot", asyncio.Semaphore(1))   # 이 이벤트 루프용 새 세마포어
        await asyncio.gather(*(bot._analyze_and_reply(send, b"", None) for _ in range(2)))

    asyncio.run(main())
    sends = [c for k, c in log if k == "send"]
    assert sum("대기 중" in c and "앞에 **1건**" in c for c in sends) == 1
    assert sends.count("ok") == 2
    assert ("edit", "🔍 내 차례예요! 분석 중…") in log
    assert any(k == "delete" for k, _ in log)
    assert bot._pending == 0


def test_pick_button_recomputes(tmp_path, monkeypatch):
    """'내 아이콘' 버튼: 작업 스레드에서 다시 계산하고 답장을 고친다 (DB 스레드 오류 재발 방지)."""
    import cv2
    from tests.synth import make_shot
    from zonebot.db import Store
    from zonebot.service import analyze

    db = tmp_path / "z.db"
    Store(db)                                   # 다른 스레드(여기)에서 먼저 만든 DB
    monkeypatch.setattr(bot, "DB_PATH", str(db))
    shot = make_shot("erangel", (410000, 440000, 90000), None, zoom=2, center=(400000, 440000),
                     icons=[("player", (0, 216, 255), 380000, 470000), ("ping", (0, 216, 255), 430000, 420000)])
    res = analyze(cv2.imencode(".png", shot)[1].tobytes(), Store(db), want_spots=True)
    assert res.me is None and len(res.icons) == 2
    edits, errors = [], []

    class Resp:
        async def defer(self):
            pass

        async def send_message(self, *a, **k):
            errors.append(a)

    class Follow:
        async def send(self, *a, **k):
            errors.append(a)

    class Inter:
        user = type("U", (), {"id": 7})()
        response = Resp()
        followup = Follow()

        async def edit_original_response(self, **kw):
            edits.append(kw)

    async def main():
        view = bot.PickMeView(res, owner_id=7)
        await view.children[1].callback(Inter())
        return view

    view = asyncio.run(main())
    assert not errors, errors
    assert edits and "내 위치 — B" in edits[0]["content"]
    assert view.res.me is view.res.icons[1]
