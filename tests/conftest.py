import pytest

from zonebot import terrain


@pytest.fixture(autouse=True)
def _terrain_tmp(tmp_path, monkeypatch):
    """수집 테스트가 진짜 data/terrain 에 높이를 쓰지 않게."""
    monkeypatch.setattr(terrain, "TERRAIN_DIR", tmp_path / "terrain_auto")
