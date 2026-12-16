"""수집 테스트용 가짜 PUBG API (네트워크 없이 경기/텔레메트리 반환)."""
import time

import requests

from tests.fake_telemetry import make

ZONES = [(400000, 450000, 200000, 60, 300), (410000, 440000, 90000, 360, 600)]


class FakeApi:
    key = "fake"
    cache = "data/cache"

    def __init__(self, delay: float = 0.0):
        self.delay = delay

    def match(self, shard, match_id):
        if match_id.startswith("gone"):
            r = requests.Response(); r.status_code = 404
            raise requests.HTTPError("404", response=r)
        if match_id.startswith("boom"):
            raise RuntimeError("network down")
        map_name = "Savage_Main" if match_id.startswith("sanhok") else "Baltic_Main"
        mtype = "official" if match_id.startswith("normal") else "competitive"
        return {"data": {"id": match_id, "attributes": {
                    "mapName": map_name, "gameMode": "squad-fpp", "matchType": mtype,
                    "createdAt": "2026-12-01T00:00:00Z"}},
                "included": [
                    {"type": "asset", "attributes": {"URL": f"https://x/{match_id}.json"}},
                    {"type": "roster", "attributes": {"stats": {"teamId": 1, "rank": 1}}},
                    {"type": "roster", "attributes": {"stats": {"teamId": 2, "rank": 7}}}]}

    def telemetry(self, url, match_id):
        time.sleep(self.delay)
        return make(ZONES, {1: (415000, 445000), 2: (380000, 470000)})


class FakeFactory:
    def __init__(self, delay=0.0):
        self.delay = delay

    def __call__(self):
        return FakeApi(self.delay)
