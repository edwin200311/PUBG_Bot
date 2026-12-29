import cv2
import pytest

from tests.synth import make_shot
from zonebot import markers as mk
from zonebot.service import analyze, compose

# BGR
YEL, ORG, GRN, BLU = (0, 216, 255), (31, 143, 255), (120, 210, 90), (255, 120, 40)
PUR, PNK, CYN = (200, 70, 150), (180, 105, 255), (230, 200, 60)   # 색약 모드에서 쓰일 법한 색


def _png(shot):
    return cv2.imencode(".png", shot)[1].tobytes()


def test_bearing_and_distance():
    assert mk.bearing((0, 0), (0, -100)) == 0      # 북
    assert mk.bearing((0, 0), (100, 0)) == 90      # 동
    assert mk.bearing((0, 0), (0, 100)) == 180     # 남
    assert mk.bearing((0, 0), (-100, 0)) == 270    # 서
    assert mk.dist_m((0, 0), (30000, 40000)) == 500
    assert mk.normalize_color("yellow") == "노랑" and mk.normalize_color("보라색") == "보라"
    assert mk.normalize_color("검정") is None


@pytest.mark.parametrize("key,size,zoom", [("erangel", (1920, 1080), 1.5), ("miramar", (2560, 1440), 3),
                                           ("taego", (1920, 1080), 4), ("rondo", (3840, 2160), 2)])
def test_distance_end_to_end(key, size, zoom):
    me, p1, p2 = (380000, 470000), (430000, 420000), (350000, 400000)
    icons = [("player", YEL, *me), ("ping", YEL, *p1), ("ping", BLU, *p2), ("player", GRN, 395000, 455000)]
    shot = make_shot(key, (410000, 440000, 90000), (400000, 450000, 200000), zoom=zoom,
                     center=(400000, 440000), size=size, icons=icons)
    r = analyze(_png(shot), None, my_color="노랑", want_spots=False)
    assert len(r.icons) == 4, [(i.label, i.color, i.px) for i in r.icons]
    # 노랑이 2개(내 아이콘 + 내 핑)지만 원형은 하나 → 그게 나
    assert r.me is not None and not r.me.pointed and mk.dist_m((r.me.x, r.me.y), me) < 25
    pings = {i.color: i for i in r.icons if i.pointed}
    assert set(pings) == {"노랑", "파랑"}
    assert abs(mk.dist_m((r.me.x, r.me.y), (pings["노랑"].x, pings["노랑"].y)) - mk.dist_m(me, p1)) < 25
    assert abs(mk.dist_m((r.me.x, r.me.y), (pings["파랑"].x, pings["파랑"].y)) - mk.dist_m(me, p2)) < 25
    b = mk.bearing((r.me.x, r.me.y), (pings["노랑"].x, pings["노랑"].y))
    assert 43 <= b <= 47 and "방위" not in r.text and "분 " not in r.text and "초" in r.text
    # 색을 안 고르면 내 위치를 정하지 않고 버튼 안내
    r2 = analyze(_png(shot), None, want_spots=False)
    assert r2.me is None and "버튼" in r2.text
    # 버튼으로 고른 것처럼 compose 하면 거리 계산
    r3 = compose(r2, None, next(i for i in r2.icons if i.color == "초록"))
    assert r3.me.color == "초록" and "내 위치" in r3.text


def test_colorblind_colors():
    icons = [("player", PUR, 380000, 470000), ("ping", PNK, 430000, 420000), ("ping", CYN, 350000, 400000)]
    shot = make_shot("erangel", (410000, 440000, 90000), None, zoom=2, center=(400000, 440000), icons=icons)
    r = analyze(_png(shot), None, my_color="보라", want_spots=False)
    assert sorted(i.color for i in r.icons) == sorted(["보라", "분홍", "하늘"]), [(i.color, i.hue) for i in r.icons]
    assert r.me is not None and r.me.color == "보라"


def test_same_color_overlap():
    """내 아이콘과 내 핑(같은 색)이 겹쳐도 두 개로 나눠 잡는다."""
    me, ping = (400000, 440000), (401500, 437000)       # 약 34m 차이 → 화면에서 겹침
    icons = [("player", YEL, *me), ("ping", YEL, *ping)]
    shot = make_shot("erangel", None, None, zoom=3, center=(400000, 440000), icons=icons)
    r = analyze(_png(shot), None, my_color="노랑", want_spots=False)
    yellow = [i for i in r.icons if i.color == "노랑"]
    assert len(yellow) == 2, [(i.label, i.px, i.pointed) for i in r.icons]


def test_team_number_full_map():
    """전체 지도: 꽉 찬 원(내 위치) + 핑, 노란 안내 글자는 아이콘이 아님. 내번호 1 = 노랑."""
    me, ping = (450000, 600000), (300000, 300000)
    shot = make_shot("erangel", (350000, 300000, 150000), None, zoom=0.55, center=(408000, 408000),
                     icons=[("dot", YEL, *me), ("ping", YEL, *ping)], banner="WARNING! RED ZONE ACTIVATED!")
    r = analyze(_png(shot), None, my_color="1", want_spots=False)
    assert len(r.icons) == 2, [(i.label, i.who, i.kind_ko, i.px) for i in r.icons]
    assert r.me is not None and not r.me.pointed and r.me.who == "1번"
    assert mk.dist_m((r.me.x, r.me.y), me) < 60
    assert "1번 핑" in r.text and "1번 플레이어" in r.text
    assert mk.normalize_color("2번") == "주황" and mk.normalize_color("4") == "청록/초록"


def test_hud_icons_ignored():
    """전체 화면 스크린샷: 왼쪽 아래 팀원 번호, 오른쪽 아래 블루칩 표시는 지도 아이콘이 아님."""
    me, ping = (380000, 470000), (430000, 420000)
    shot = make_shot("erangel", None, None, zoom=2, center=(400000, 440000),
                     icons=[("player", YEL, *me), ("ping", YEL, *ping)])
    h, w = shot.shape[:2]
    for (x, y), col in (((int(0.04 * w), int(0.88 * h)), (60, 60, 235)),      # 팀원 목록 번호 (빨강)
                        ((int(0.92 * w), int(0.82 * h)), (230, 160, 40))):    # 블루칩 (파랑)
        cv2.circle(shot, (x, y), 13, col, -1, cv2.LINE_AA)
        cv2.circle(shot, (x, y), 8, (40, 40, 40), -1, cv2.LINE_AA)
    r = analyze(_png(shot), None, my_color="1", want_spots=False)
    assert [(i.who, i.kind_ko) for i in r.icons] == [("1번", "핑"), ("1번", "플레이어")], \
        [(i.who, i.kind_ko, i.px) for i in r.icons]


def test_ping_on_pale_buildings():
    """미라마 마을처럼 연노랑 건물(지붕)이 줄지어 있고 핑이 그 위에 붙어 있어도 핑을 찾아야 함."""
    import numpy as np
    me, ping = (380000, 470000), (430000, 420000)
    kw = dict(zoom=2, center=(400000, 440000))
    a = make_shot("miramar", None, None, icons=[("player", ORG, *me), ("ping", YEL, *ping)], **kw)
    b = make_shot("miramar", None, None, icons=[("player", ORG, *me)], **kw)
    icon = np.abs(a.astype(int) - b).sum(2) > 30
    ys, xs = np.nonzero(icon)
    yb = int(ys.max())                       # 핑 끝 높이에 건물 줄을 깐다
    pale = a.copy()
    for k in range(-6, 7):
        x = int(xs.mean()) + k * 16
        cv2.rectangle(pale, (x - 6, yb - 14), (x + 6, yb + 2), (190, 245, 255), -1)   # 연노랑 지붕 (채도 ~60)
    pale[icon] = a[icon]                    # 핑은 지붕 위에 그려짐
    r = analyze(_png(pale), None, my_color="2", want_spots=False)
    pings = [i for i in r.icons if i.pointed and i.who == "1번"]
    assert len(pings) == 1, [(i.who, i.kind_ko, i.px) for i in r.icons]
    assert mk.dist_m((pings[0].x, pings[0].y), ping) < 40
    assert "1번 핑" in r.text and "내 위치" in r.text


def test_numbered_squares_ignored_and_stacked_icons():
    """번호 붙은 보라 네모 표시는 아이콘이 아님 + 내 아이콘 위에 같은 번호 핑이 겹치면 내 아이콘을 내 위치로."""
    me = (420000, 450000)
    shot = make_shot("rondo", None, None, zoom=1.5, center=(408000, 408000),
                     icons=[("ping", ORG, me[0] - 2500, me[1] - 1500), ("player", ORG, *me)])
    h, w = shot.shape[:2]
    for k, (fx, fy) in enumerate([(0.3, 0.2), (0.6, 0.25), (0.35, 0.7), (0.7, 0.75), (0.45, 0.35)]):
        x, y = int(fx * w), int(fy * h)
        cv2.rectangle(shot, (x - 13, y - 13), (x + 13, y + 13), (40, 20, 30), -1)
        cv2.rectangle(shot, (x - 11, y - 11), (x + 11, y + 11), (220, 70, 170), -1)   # 보라 네모
        cv2.putText(shot, str(k + 10), (x - 10, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    r = analyze(_png(shot), None, my_color="2", want_spots=False)
    assert all(i.color != "보라" for i in r.icons), [(i.color, i.px) for i in r.icons]
    assert r.me is not None and not r.me.pointed and mk.dist_m((r.me.x, r.me.y), me) < 40
    assert "내 위치" in r.text
