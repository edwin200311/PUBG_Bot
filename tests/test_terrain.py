"""자리 종류(건물·능선·단차·야지) + 지형 꿀자리."""
import random

import numpy as np
import pytest

from tests.fake_telemetry import make
from zonebot import terrain
from zonebot.db import Store
from zonebot.recommend import recommend
from zonebot.telemetry import extract_samples

BLD = (355207, 512191)      # 에란겔 건물 (assets/buildings/erangel.png 기준)
BLD2, BLD3 = (411379, 479065), (380906, 471352)
OPEN = (376922, 521953)     # 주변 160m 안에 건물 없는 곳
STEP = (395000, 470000)
ZONES = [(400000, 450000, 200000, 60, 300), (405000, 445000, 92000, 360, 600)]


@pytest.fixture
def hills(tmp_path, monkeypatch):
    """가짜 높이 지도: 평지 100m + OPEN 에 높이 15m 언덕 + STEP 동쪽으로 8m 낭떠러지."""
    monkeypatch.setattr(terrain, "TERRAIN_DIR", tmp_path / "terrain")
    n = terrain.grid_n("erangel")
    yy, xx = np.mgrid[:n, :n] * 1000.0 + 500
    h = 100 + 15 * np.exp(-((xx - OPEN[0]) ** 2 + (yy - OPEN[1]) ** 2) / (2 * 5000.0 ** 2))
    h += np.where((xx > STEP[0]) & (np.abs(yy - STEP[1]) < 20000), -8, 0)
    hs = terrain.HeightStore(tmp_path / "terrain")
    idx = np.arange(n * n)
    hs.add("erangel", idx, (h.ravel() * 100).astype(np.float32), np.full(n * n, 3))
    hs.save()
    return hs


def test_buildings_mask():
    assert terrain.near_building("erangel", [BLD[0]], [BLD[1]])[0]
    assert not terrain.near_building("erangel", [OPEN[0]], [OPEN[1]])[0]
    for key in ("erangel", "miramar", "rondo", "taego"):
        m = terrain.building_mask(key)
        assert m is not None and 0.003 < (m > 0).mean() < 0.15


def test_heights_from_events_skip_plane():
    ev = [{"_T": "LogPlayerPosition", "character": {"location": {"x": 5500, "y": 1500, "z": z}}}
          for z in (3000, 2000, 2500)]
    ev.append({"_T": "LogPlayerPosition", "vehicle": {"vehicleType": "TransportAircraft"},
               "character": {"location": {"x": 5500, "y": 1500, "z": 100}}})
    idx, zmin, cnt = terrain.heights_from_events(ev, "erangel")
    assert list(idx) == [1 * terrain.grid_n("erangel") + 5] and zmin[0] == 2000 and cnt[0] == 3


def test_classify(hills):
    assert terrain.classify("erangel", *BLD)[0] == "building"
    kind, note = terrain.classify("erangel", *OPEN)
    assert kind == "ridge" and "높음" in note
    assert terrain.classify("erangel", STEP[0] - 500, STEP[1])[0] == "step"
    assert terrain.classify("erangel", 380000, 600000)[0] == "open"
    assert terrain.kind_ko("ridge") == "⛰️ 능선"


def test_classify_without_heights(tmp_path, monkeypatch):
    monkeypatch.setattr(terrain, "TERRAIN_DIR", tmp_path / "none")
    assert terrain.classify("erangel", *OPEN)[0] == "terrain"
    assert terrain.classify("erangel", *BLD)[0] == "building"


def _seed_ridge(st, ridge_every, ridge_rank):
    rnd = random.Random(2)
    for i in range(40):
        j = lambda s: rnd.uniform(-s, s)
        teams = {1: (BLD[0] + j(500) - 450, BLD[1] + j(500)),
                 2: (BLD2[0] + j(500) - 450, BLD2[1] + j(500)),
                 3: (BLD3[0] + j(500) - 450, BLD3[1] + j(500))}
        if i % ridge_every == 0:
            teams[4] = (OPEN[0] + j(1500) - 450, OPEN[1] + j(1500))
        st.add_match({"id": f"m{i}", "game_mode": "squad-fpp"}, "tournament",
                     extract_samples(make(ZONES, teams), f"m{i}", {1: 6, 2: 7, 3: 8, 4: ridge_rank}), "test")


def test_ridge_only_when_better(tmp_path, hills):
    """지형 자리는 억지로 넣지 않는다: 덜 쓰이고 성과도 낮으면 TOP 3 밖, 더 많이 쓰이고 성과가 좋으면 1순위."""
    a = Store(tmp_path / "a.db")
    _seed_ridge(a, ridge_every=4, ridge_rank=12)
    rec = recommend(a, "erangel", 405000, 445000, 92000)
    assert all(sp.kind == "building" for sp in rec.spots), rec.spots
    b = Store(tmp_path / "b.db")
    _seed_ridge(b, ridge_every=1, ridge_rank=1)
    rec = recommend(b, "erangel", 405000, 445000, 92000)
    assert rec.spots[0].kind == "ridge" and np.hypot(rec.spots[0].x - OPEN[0], rec.spots[0].y - OPEN[1]) < 3000


def test_parachute_heights_ignored():
    """착지 전(낙하산) 위치는 탈것 정보가 없어도 높이에서 뺀다."""
    pos = lambda z: {"_T": "LogPlayerPosition", "character": {"accountId": "a", "location": {"x": 5500, "y": 1500, "z": z}}}
    ev = [pos(90000), pos(60000), {"_T": "LogParachuteLanding", "character": {"accountId": "a"}}, pos(2000), pos(2500)]
    idx, zmin, cnt = terrain.heights_from_events(ev, "erangel")
    assert zmin[0] == 2000 and cnt[0] == 2


def test_spikes_dropped():
    h = np.full((9, 9), 50.0)
    h[4, 4] = 700.0          # 예전 데이터: 낙하산 높이가 섞인 칸
    h[2, 6] = 58.0           # 진짜 작은 언덕
    g = terrain._drop_spikes(h)
    assert np.isnan(g[4, 4]) and g[2, 6] == 58.0
