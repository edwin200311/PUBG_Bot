import asyncio
import threading
import time

import pytest

from zonebot import bot


@pytest.fixture(autouse=True)
def fresh_queue(monkeypatch):
    """테스트마다 새 이벤트 루프를 쓰므로 대기열 상태도 새로."""
    monkeypatch.setattr(bot, "_slot", asyncio.Semaphore(bot.CONCURRENCY))
    monkeypatch.setattr(bot, "_pending", 0)
    monkeypatch.setattr(bot, "_views", [], raising=False)
    yield
    bot._worker.submit(lambda: None).result()      # 앞 테스트의 느린 작업이 끝날 때까지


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


def test_timeout_does_not_overlap_jobs(monkeypatch):
    """시간 초과로 포기한 작업이 아직 도는 동안 다음 분석을 겹쳐 돌리지 않는다 (메모리 2배 방지)."""
    running, peak, sent = 0, 0, []
    lock = threading.Lock()

    def job(image, *a):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.4 if image == b"slow" else 0.05)
        with lock:
            running -= 1
        return type("R", (), {"image_png": None, "text": "ok", "icons": []})()

    monkeypatch.setattr(bot, "_run", job)
    monkeypatch.setattr(bot, "TIMEOUT", 0.2)

    async def send(content=None, **k):
        sent.append(content)

    async def main():
        await asyncio.gather(bot._analyze_and_reply(send, b"slow", None),
                             bot._analyze_and_reply(send, b"fast", None))

    asyncio.run(main())
    assert peak == 1
    assert any("초 안에" in c for c in sent) and "ok" in sent
    assert bot._pending == 0


def test_discord_failures_never_stop_the_queue(monkeypatch):
    """대기 안내·결과 전송이 전부 실패해도(권한 없음·메시지 삭제) 대기열이 막히지 않는다."""
    import discord

    class R:
        status, reason = 403, "Forbidden"

    calls = []

    async def send(**kw):
        calls.append(kw.get("content"))
        raise discord.Forbidden(R(), "no")

    monkeypatch.setattr(bot, "_run", lambda *a: (time.sleep(0.05), type(
        "R", (), {"image_png": b"x", "text": "ok", "icons": []})())[1])

    async def main():
        await asyncio.gather(*(bot._analyze_and_reply(send, b"", None) for _ in range(4)))
        await bot._analyze_and_reply(send, b"", None)      # 뒤에 온 요청도 정상 처리

    asyncio.run(main())
    assert bot._pending == 0
    assert calls.count("ok") >= 4                           # 실패 후 글만 다시 보내기까지 시도


def _icon_result():
    import cv2
    from tests.synth import make_shot
    from zonebot.service import analyze
    shot = make_shot("erangel", (410000, 440000, 90000), None, zoom=2, center=(400000, 440000),
                     icons=[("player", (0, 216, 255), 380000, 470000), ("ping", (0, 216, 255), 430000, 420000)])
    return analyze(cv2.imencode(".png", shot)[1].tobytes(), None, want_spots=False)


def test_button_spam_strangers_and_double_clicks(monkeypatch):
    """여러 명이 동시에 버튼 연타: 남은 거절, 주인 연타는 1번만 계산, 예외 없음."""
    res = _icon_result()
    computed, said = [], []

    def recompose(r, icon):
        computed.append(icon.label)
        time.sleep(0.1)
        from zonebot.service import compose
        return compose(r, None, icon)

    monkeypatch.setattr(bot, "_recompose", recompose)

    class Inter:
        def __init__(self, uid):
            self.user = type("U", (), {"id": uid})()
            outer = self

            class Resp:
                async def defer(s, **k):
                    pass

                async def send_message(s, content, **k):
                    said.append(content)

            class F:
                async def send(s, content, **k):
                    said.append(content)
            self.response, self.followup = Resp(), F()

        async def edit_original_response(self, **kw):
            said.append("edit")

    async def main():
        view = bot.PickMeView(res, owner_id=1)
        presses = [view.children[i % 2].callback(Inter(1 if i % 3 else 2)) for i in range(12)]
        await asyncio.gather(*presses)
        return view

    view = asyncio.run(main())
    assert sum("요청한 사람만" in s for s in said) == 4
    assert len(computed) == 1 and said.count("edit") == 1     # 연타는 계산 중 안내만
    assert sum("계산 중" in s for s in said) == 7
    assert not view.busy and bot._pending == 0


def test_old_buttons_are_retired(monkeypatch):
    """결과가 많이 쌓이면 오래된 버튼부터 끄고 메모리를 돌려준다."""
    monkeypatch.setattr(bot, "MAX_VIEWS", 3)
    res = _icon_result()

    class M:
        async def edit(self, **k):
            pass

    async def main():
        vs = []
        for _ in range(5):
            r = bot.Result(**{**res.__dict__})
            v = bot.PickMeView(r, 1)
            v.register(M())
            vs.append(v)
        await asyncio.sleep(0.05)
        return vs

    vs = asyncio.run(main())
    assert len(bot._views) == 3
    assert vs[0].res is None and vs[1].res is None and vs[4].res is not None
    assert all(c.disabled for c in vs[0].children)
    assert vs[4].res.image_png is None                        # 보낸 그림은 메모리에서 버림
