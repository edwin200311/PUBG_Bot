"""테스트용 가짜 텔레메트리. 실제 형식(_T, _D, gameState, character...)을 따른다."""
from datetime import datetime, timedelta, timezone

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _d(s):
    return (T0 + timedelta(seconds=s)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def make(zones, teams, map_name="Baltic_Main", deaths=None, step=10):
    """zones: [(wx,wy,wr, t_appear, t_close)], teams: {teamId: (x,y)} 고정 위치."""
    ev = [{"_T": "LogMatchStart", "_D": _d(0), "mapName": map_name}]
    end = zones[-1][4] + 120
    deaths = deaths or {}
    for t in range(0, end, step):
        cur = None
        for z in zones:
            if t >= z[3]:
                cur = z
        if cur:
            prev_r = 400000
            sr = cur[2] if t >= cur[4] else prev_r
            ev.append({"_T": "LogGameStatePeriodic", "_D": _d(t), "gameState": {
                "safetyZonePosition": {"x": cur[0], "y": cur[1], "z": 0}, "safetyZoneRadius": sr,
                "poisonGasWarningPosition": {"x": cur[0], "y": cur[1], "z": 0},
                "poisonGasWarningRadius": cur[2]}})
        for tid, (x, y) in teams.items():
            for i in range(4):
                aid = f"acc_{tid}_{i}"
                if deaths.get(tid, 1e9) <= t:
                    continue
                ev.append({"_T": "LogPlayerPosition", "_D": _d(t), "character": {
                    "accountId": aid, "teamId": tid, "health": 100,
                    "location": {"x": x + i * 300, "y": y, "z": 0}}})
    for tid, td in deaths.items():
        for i in range(4):
            ev.append({"_T": "LogPlayerKillV2", "_D": _d(td),
                       "victim": {"accountId": f"acc_{tid}_{i}", "teamId": tid}})
    ev.sort(key=lambda e: e["_D"])
    return ev
