"""비행기 경로 인식 + 낙하 계획 + 고정 차량."""
import math

import cv2
import pytest

from tests.synth import make_shot
from zonebot import flight, vehicles
from zonebot import markers as mk
from zonebot.detect import detect
from zonebot.service import analyze, compose, vehicle_overview

Y = (0, 216, 255)   # 1번(노랑)


def _err_m(line, truth):
    ax, ay, bx, by = line
    L = math.hypot(bx - ax, by - ay)
    return max(abs((bx - ax) * (ay - p[1]) - (ax - p[0]) * (by - ay)) / L / 100 for p in truth)


@pytest.mark.parametrize("key,path,zoom,center", [
    ("erangel", ((100000, 200000), (700000, 650000)), 2, (420000, 440000)),
    ("erangel", ((100000, 600000), (800000, 100000)), 1, (408000, 408000)),
    ("miramar", ((0, 400000), (816000, 430000)), 1, (408000, 408000)),
    ("taego", ((300000, 0), (310000, 816000)), 1.5, (350000, 420000)),
    ("rondo", ((200000, 0), (600000, 816000)), 2, (400000, 400000)),
])
@pytest.mark.parametrize("rings", [False, True])
def test_find_flight_line(key, path, zoom, center, rings):
    white = (center[0], center[1], 120000) if rings else None
    blue = (center[0] + 20000, center[1], 300000) if rings else None
    shot = make_shot(key, white, blue, zoom=zoom, center=center, flight=path)
    det = detect(shot, None, keep_ref=True)
    rs = [c.px for c in (det.white, det.blue) if c is not None]
    line = flight.find_line(shot, det.ref_warp, det.transform, det.map_key, rs, mk.hud_rects(shot.shape))
    assert line is not None and _err_m(line, path) < 15


@pytest.mark.parametrize("key", ["erangel", "miramar", "rondo"])
def test_no_flight_line(key):
    shot = make_shot(key, (400000, 420000, 120000), (420000, 420000, 300000), zoom=1, center=(408000, 408000))
    det = detect(shot, None, keep_ref=True)
    rs = [c.px for c in (det.white, det.blue) if c is not None]
    assert flight.find_line(shot, det.ref_warp, det.transform, det.map_key, rs, mk.hud_rects(shot.shape)) is None


def test_plan_status_and_cars():
    line = (0, 816000, 816000, 0)                       # 대각선
    near = flight.make_plan("erangel", line, (408000 + 20000, 408000 + 20000))     # 약 283m
    assert near.status == "fast" and len(near.jump) == 2
    assert near.status == "fast" and abs(math.hypot(near.jump[0][0] - near.target[0], near.jump[0][1] - near.target[1]) / 100 - 600) < 1
    mid = flight.make_plan("erangel", line, (408000 + 50000, 408000 + 50000))      # 약 707m → 900m 에서 점프
    assert mid.status == "mid" and len(mid.jump) == 2
    assert abs(math.hypot(mid.jump[1][0] - mid.target[0], mid.jump[1][1] - mid.target[1]) / 100 - 900) < 1
    txt = "\n".join(flight.plan_lines(mid, "erangel", "1번 핑"))
    assert "180km/h" in txt and "100m 전" in txt and "900m" in txt and "JUMP 원" in txt
    gl = flight.make_plan("erangel", line, (408000 + 70000, 408000 + 70000))       # 약 990m
    assert gl.status == "glide" and gl.jump == [gl.foot]
    far = flight.make_plan("erangel", (100000, 600000, 800000, 100000), (150000, 250000))
    assert far.status == "far" and far.run_m > 0
    assert far.cars and all(o.glide_m <= far.max_m and o.drive_m < far.d for o in far.cars)
    assert all(o.total_s < far.run_s for o in far.cars)
    assert far.cars == sorted(far.cars, key=lambda o: o.total_s)


def test_drop_command_flow():
    """경로 + 1번 핑 → 계획. 번호를 모르면 버튼으로 목적지 고르기."""
    path = ((100000, 600000), (800000, 100000))
    shot = make_shot("erangel", None, None, zoom=1, center=(408000, 408000), flight=path,
                     icons=[("ping", Y, 150000, 250000)])
    data = cv2.imencode(".png", shot)[1].tobytes()
    res = analyze(data, None, None, "1", mode="flight")
    assert res.flight_line is not None and res.me is not None
    assert "한 번에는 못 가요" in res.text and "고정 차량 타고 가기" in res.text
    assert res.image_png[:2] == b"\xff\xd8"
    res2 = analyze(data, None, None, None, mode="flight")
    assert res2.me is res2.icons[0]          # 핑이 하나뿐이면 번호 없이도 목적지
    again = compose(res2, None, res2.icons[0])        # 버튼으로 다시 고르기
    assert "낙하 계획" in again.text and again.me is again.icons[0]


def test_drop_without_path():
    shot = make_shot("erangel", None, None, zoom=1, center=(408000, 408000), icons=[("ping", Y, 400000, 400000)])
    res = analyze(cv2.imencode(".png", shot)[1].tobytes(), None, None, "1", mode="flight")
    assert "비행기 경로" in res.text and "찾지 못했어요" in res.text


def test_vehicle_data_and_commands():
    for key in ("erangel", "miramar", "rondo", "taego"):
        assert len(vehicles.all_(key)) >= 20
        assert vehicle_overview(key).image_png
    v, d = vehicles.nearest("erangel", 400000, 400000, 1)[0]
    assert v.kind == "land" and d < 2000 and v.name in ("다시아", "UAZ")
    shot = make_shot("erangel", (400000, 450000, 90000), None, zoom=2, center=(400000, 440000),
                     icons=[("player", Y, 380000, 470000)])
    data = cv2.imencode(".png", shot)[1].tobytes()
    res = analyze(data, None, None, "1", mode="vehicle")
    assert "가까운 고정 차량" in res.text and res.text.count("🏃") == 3
    zone = analyze(data, None, None, "1")
    assert "가장 가까운 고정 차량" in zone.text


@pytest.mark.parametrize("size,q", [((1440, 810), 75), ((1280, 720), 85), ((1920, 1080), 70)])
def test_small_jpeg_ping_is_target(size, q):
    """대기실 사진처럼 작게 찍히고 JPEG 로 뭉개진 핑 + 꽉 찬 내 아이콘: 핑을 목적지로 골라야 함."""
    path = ((0, 400000), (816000, 430000))
    shot = make_shot("miramar", None, None, zoom=1, center=(408000, 408000), size=size, flight=path,
                     icons=[("ping", Y, 560000, 530000), ("player", Y, 250000, 250000)])
    data = cv2.imencode(".jpg", shot, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()
    res = analyze(data, None, None, None, mode="flight")
    assert res.me is not None and res.me.pointed, [(i.label, i.pointed) for i in res.icons]
    assert mk.dist_m((res.me.x, res.me.y), (560000, 530000)) < 80
    assert "찾지 못했어요" not in res.text


def test_player_icon_never_auto_target():
    """핑을 못 찾고 내 아이콘(동그란 것)만 있으면 그걸 목적지로 쓰지 않고 핑을 찍어 달라고 안내."""
    path = ((0, 400000), (816000, 430000))
    shot = make_shot("miramar", None, None, zoom=1, center=(408000, 408000), flight=path,
                     icons=[("player", Y, 560000, 530000)])
    data = cv2.imencode(".png", shot)[1].tobytes()
    for color in (None, "1"):
        res = analyze(data, None, None, color, mode="flight")
        assert len(res.icons) == 1 and not res.icons[0].pointed
        assert res.me is None, res.text
        assert "목적지 핑" in res.text and "내 위치" in res.text
        again = compose(res, None, res.icons[0])        # 버튼으로 직접 고르면 계산은 해 줌
        assert again.me is again.icons[0] and "낙하 계획" in again.text


@pytest.mark.parametrize("rev", [False, True])
def test_flight_direction_from_lobby_path(rev):
    """대기실 경로: 출발점 흰 동그라미 → 끝 흰 화살표. 방향을 알면 먼저 지나는 점프 지점 하나만."""
    a, b = (150000, 650000), (750000, 150000)
    if rev:
        a, b = b, a
    tgt = (430000 + 25000, 400000 + 25000)
    shot = make_shot("erangel", None, None, zoom=1, center=(408000, 408000), flight=(a, b), flight_ends=True,
                     icons=[("ping", Y, *tgt)])
    res = analyze(cv2.imencode(".png", shot)[1].tobytes(), None, None, "1", mode="flight")
    ln = res.flight_line
    assert ln is not None and ln.directed
    u = (ln[2] - ln[0], ln[3] - ln[1])
    assert u[0] * (b[0] - a[0]) + u[1] * (b[1] - a[1]) > 0          # 비행 방향이 맞음
    plan = flight.make_plan("erangel", ln, (res.me.x, res.me.y))
    assert plan.directed and len(plan.jump) == 1
    j = plan.jump[0]
    # 먼저 지나는 점 = 출발점 쪽
    assert math.hypot(j[0] - a[0], j[1] - a[1]) < math.hypot(plan.foot[0] - a[0], plan.foot[1] - a[1])
    assert "JUMP** 지점" in res.text


def test_no_direction_without_ends():
    shot = make_shot("erangel", None, None, zoom=1, center=(408000, 408000), flight=((150000, 650000), (750000, 150000)),
                     icons=[("ping", Y, 455000, 425000)])
    res = analyze(cv2.imencode(".png", shot)[1].tobytes(), None, None, "1", mode="flight")
    assert res.flight_line is not None and not res.flight_line.directed
    assert "JUMP 원" in res.text


def test_far_car_uses_early_jump():
    """차량까지 가는 경우도 차량이 600m 안이면 '마커 거리 600m' 점프, 방향을 알면 먼저 지나는 점."""
    a, b = (100000, 600000), (800000, 100000)
    far = flight.make_plan("erangel", flight.FlightLine((*a, *b), True), (150000, 250000))
    assert far.status == "far" and far.cars
    o = far.cars[0]
    if o.glide_m <= far.mid_m:
        assert o.jump_r in (far.fast_m, far.mid_m)
        dist = math.hypot(o.jump[0] - o.vehicle.x, o.jump[1] - o.vehicle.y) / 100
        assert abs(dist - max(o.jump_r, o.glide_m)) < 2
        assert math.hypot(o.jump[0] - a[0], o.jump[1] - a[1]) <= math.hypot(far.foot[0] - a[0], far.foot[1] - a[1]) + 1e5
        assert "km/h" in "\n".join(flight.plan_lines(far, "erangel", "1번 핑"))
