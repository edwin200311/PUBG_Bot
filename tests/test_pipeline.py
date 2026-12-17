import random

import pytest

from zonebot import maps
from zonebot.db import Store
from zonebot.detect import detect
from zonebot.recommend import recommend
from zonebot.service import analyze
from zonebot.telemetry import extract_phases, extract_samples
from tests.fake_telemetry import make
from tests.synth import make_shot
import cv2


ZONES = [(400000, 450000, 200000, 60, 300), (410000, 440000, 90000, 360, 600)]


def test_phases_and_samples():
    ev = make(ZONES, {1: (420000, 430000), 2: (300000, 300000)}, deaths={2: 500})
    ph = extract_phases(ev)
    assert [p.phase for p in ph] == [1, 2]
    assert ph[1].wr == 90000 and ph[1].t_close >= ph[1].t_start
    s = extract_samples(ev, "m1", {1: 1, 2: 10})
    p1 = [x for x in s if x.phase == 1]
    assert {x.team_id for x in p1} == {1, 2}
    t1 = next(x for x in p1 if x.team_id == 1)
    assert abs(t1.x - 420450) < 1 and t1.n_alive == 4 and t1.rank == 1 and t1.survived_next == 1
    t2 = next(x for x in p1 if x.team_id == 2)
    assert t2.survived_next == 0
    assert all(x.team_id == 1 for x in s if x.phase == 2)  # 2팀은 2페이즈 닫히기 전 사망


def _seed(store, n=40):
    rnd = random.Random(1)
    spots = {"A": (415000, 445000), "B": (380000, 470000), "C": (440000, 400000)}
    for i in range(n):
        jitter = lambda: rnd.uniform(-1500, 1500)
        teams = {1: (spots["A"][0] + jitter(), spots["A"][1] + jitter()),
                 2: (spots["B"][0] + jitter(), spots["B"][1] + jitter()),
                 3: (spots["C"][0] + jitter(), spots["C"][1] + jitter()),
                 4: (rnd.uniform(330000, 490000), rnd.uniform(380000, 520000))}
        ranks = {1: 1 + rnd.randint(0, 2), 2: 4 + rnd.randint(0, 3), 3: 10 + rnd.randint(0, 4), 4: 12}
        if i % 3 == 0:
            teams.pop(3)
        ev = make(ZONES, teams, deaths={3: 650} if 3 in teams else None)
        store.add_match({"id": f"m{i}", "game_mode": "squad-fpp"}, "tournament",
                        extract_samples(ev, f"m{i}", ranks), "test")
    store.add_spot_name("erangel", *spots["A"], "테스트 A 건물")


def test_recommend(tmp_path):
    st = Store(tmp_path / "t.db")
    _seed(st)
    rec = recommend(st, "erangel", 405000, 445000, 92000)
    assert len(rec.spots) == 3, rec.message
    assert rec.spots[0].name == "테스트 A 건물"
    assert rec.phase_guess == 2
    empty = recommend(st, "miramar", 405000, 445000, 92000)
    assert not empty.spots and empty.message


@pytest.mark.parametrize("key", list(maps.MAPS))
def test_detect_synthetic(key):
    white, blue = (400000, 420000, 70000), (420000, 400000, 160000)
    det = detect(make_shot(key, white, blue, zoom=2.5, center=(410000, 410000), seed=3))
    assert det.map_key == key
    assert abs(det.white.x - white[0]) < 1500 and abs(det.white.y - white[1]) < 1500
    assert abs(det.white.r - white[2]) / white[2] < 0.03
    assert det.blue is not None and abs(det.blue.r - blue[2]) / blue[2] < 0.03


def test_analyze_end_to_end(tmp_path):
    st = Store(tmp_path / "t.db")
    _seed(st)
    shot = make_shot("erangel", (410000, 440000, 90000), (400000, 450000, 200000), zoom=2)
    res = analyze(cv2.imencode(".png", shot)[1].tobytes(), st)
    assert res.rec and len(res.rec.spots) == 3, res.text
    assert res.image_png[:2] == b"\xff\xd8"   # JPEG
    (tmp_path / "out.png").write_bytes(res.image_png)
    print(res.text)
