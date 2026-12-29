import time

from zonebot.collect import ingest_many
from zonebot.db import Store
from tests.fake_api import FakeApi, FakeFactory

IDS = [f"m{i}" for i in range(8)] + ["sanhok1", "normal1", "gone1", "boom1"]


def _rows(st):
    return st.conn.execute("SELECT match_id, phase, team_id, round(x), round(y), rank, survived_next "
                           "FROM samples ORDER BY 1,2,3").fetchall()


def test_parallel_equals_sequential(tmp_path):
    a, b = Store(tmp_path / "a.db"), Store(tmp_path / "b.db")
    na = ingest_many(FakeApi(), a, "steam", IDS, "ranked", require_competitive=True, workers=1)
    nb = ingest_many(FakeApi(), b, "steam", IDS, "ranked", require_competitive=True, workers=3,
                     api_factory=FakeFactory())
    assert na == nb > 0
    assert [tuple(r) for r in _rows(a)] == [tuple(r) for r in _rows(b)]
    skipped = {r["id"]: r["reason"] for r in b.conn.execute("SELECT * FROM skipped_matches")}
    assert set(skipped) == {"sanhok1", "normal1", "gone1"}          # 404 도 건너뜀으로 기록
    assert "boom1" not in skipped                                    # 일시적 오류는 다음에 재시도
    # 다시 돌리면 실패했던 것만 재시도하고 나머지는 건너뜀
    assert ingest_many(FakeApi(), b, "steam", IDS, "ranked", require_competitive=True, workers=1) == 0


def test_parallel_is_faster(tmp_path):
    ids = [f"m{i}" for i in range(12)]
    t = time.time()
    ingest_many(FakeApi(0.3), Store(tmp_path / "s.db"), "steam", ids, "ranked", workers=1)
    seq = time.time() - t
    t = time.time()
    ingest_many(FakeApi(), Store(tmp_path / "p.db"), "steam", ids, "ranked", workers=4,
                api_factory=FakeFactory(0.3))
    par = time.time() - t
    print(f"순차 {seq:.1f}s / 동시4 {par:.1f}s")
    assert par < seq * 0.6


def test_heights_collected_and_backfill(tmp_path):
    """수집하면 지형 높이도 쌓이고, terrain 명령은 이미 넣은 경기를 다시 받지 않는다."""
    from zonebot import terrain
    from zonebot.collect import backfill_terrain
    st = Store(tmp_path / "h.db")
    ingest_many(FakeApi(), st, "steam", IDS, "ranked", workers=3, api_factory=FakeFactory())
    hs = terrain.HeightStore()
    assert hs.coverage("erangel") > 0 and hs.is_done("m0")
    assert backfill_terrain(FakeApi(), st, workers=1, days=100000) == 0     # 모두 이미 들어감
    (terrain.TERRAIN_DIR / "matches.txt").unlink()
    assert backfill_terrain(FakeApi(), st, workers=1, days=100000) > 0
