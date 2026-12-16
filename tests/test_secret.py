"""비밀의 방: 가장 가까운 곳 찾기 + 봇 응답 형식."""
import json

import cv2

from zonebot import markers as mk
from zonebot import secret
from zonebot.service import analyze, compose, secret_overview
from tests.synth import make_shot

YEL, GRN = (0, 220, 255), (70, 200, 60)


def _rooms(tmp_path, monkeypatch):
    p = tmp_path / "rooms.json"
    p.write_text(json.dumps({"에란겔": [{"name": "가까운 곳", "x": 3900, "y": 4700},
                                        {"name": "먼 곳", "x": 1000, "y": 1000},
                                        {"name": "중간", "x": 4500, "y": 4100}],
                             "miramar": []}, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("ZB_SECRET_ROOMS", str(p))


def test_nearest(tmp_path, monkeypatch):
    _rooms(tmp_path, monkeypatch)
    near = secret.nearest("erangel", 380000, 470000)
    assert [r.name for r, _ in near] == ["가까운 곳", "중간", "먼 곳"]
    assert abs(near[0][1] - 100) < 1 and near[0][0].no == 1
    assert secret.nearest("miramar", 0, 0) == [] and secret.rooms("taego") == []


def test_secret_from_screenshot(tmp_path, monkeypatch):
    _rooms(tmp_path, monkeypatch)
    me = (380000, 470000)
    shot = make_shot("erangel", (410000, 440000, 90000), (400000, 450000, 200000), zoom=2.0,
                     center=(400000, 440000), size=(1920, 1080),
                     icons=[("player", YEL, *me), ("player", GRN, 430000, 420000)])
    ok, buf = cv2.imencode(".png", shot)
    r = analyze(buf.tobytes(), None, my_color="노랑", want_spots=False, want_secret=True)
    assert r.me is not None and r.me.color == "노랑"
    assert "가까운 비밀의 방" in r.text and "1번 (가까운 곳)" in r.text and r.image_png
    assert "꿀자리" not in r.text and "핑 · 팀원" not in r.text
    # 색을 안 고르면 버튼 안내, 버튼으로 고르면 다시 계산
    r2 = analyze(buf.tobytes(), None, want_spots=False, want_secret=True)
    assert r2.me is None and "버튼" in r2.text
    r3 = compose(r2, None, next(i for i in r2.icons if i.color == "초록"))
    assert r3.want_secret and "가까운 비밀의 방" in r3.text


def test_overview(tmp_path, monkeypatch):
    _rooms(tmp_path, monkeypatch)
    r = secret_overview("erangel")
    assert "3곳" in r.text and r.image_png
    assert "등록되지 않았" in secret_overview("miramar").text
