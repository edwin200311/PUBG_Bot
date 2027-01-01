"""스크린샷 한 장 → 인식 + 추천 + 거리 계산 + 결과 이미지 (봇/CLI 공용).

analyze()  : 무거운 단계 (지도 대조, 원·아이콘 인식) — 한 번만
compose()  : 가벼운 단계 (내 위치 기준 거리, 추천, 그림) — '내 아이콘' 버튼을 누를 때마다 다시
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import maps
from . import markers as mk
from . import flight as fl
from . import secret
from . import vehicles as vh
from .db import Store
from .detect import WORK_MAX, Detection, detect, shrink
from . import terrain
from .recommend import Recommendation, recommend
from .render import render


@dataclass
class Result:
    detection: Detection
    rec: Recommendation | None
    image_png: bytes | None
    text: str
    icons: list = field(default_factory=list)
    me: mk.Marker | None = None
    want_spots: bool = True
    my_color: str | None = None
    want_secret: bool = False
    bg: tuple | None = None      # (스크린샷 JPEG, 지도px→스크린샷px) — 결과 그림 배경용
    mode: str = ""               # "" (자기장·거리) / "vehicle" (/차량) / "flight" (/낙하)
    flight_line: tuple | None = None   # 찾은 비행기 경로 (ax, ay, bx, by) cm
    bg_img: np.ndarray | None = None   # 첫 그림 때만 쓰는 풀린 배경 (그린 뒤 바로 버림)

    @property
    def pings(self):   # 이전 버전 호환: 나를 뺀 아이콘
        return [i for i in self.icons if i is not self.me]


def pct(v: float) -> str:
    return f"{v * 100:.0f}%"


def _zone_lines(det: Detection, me) -> list[str]:
    out = []
    if me is None:
        return out
    p = (me.x, me.y)
    if det.blue is not None and mk.zone_gap_m(p, det.blue) > 0:
        g = mk.zone_gap_m(p, det.blue)
        out.append(f"> 🚨 **파란 자기장 밖!** 안쪽까지 **{g:,.0f}m**　{mk.travel(g)}")
    if det.white is not None:
        g = mk.zone_gap_m(p, det.white)
        if g > 0:
            out.append(f"> ⚪ 흰 원까지 **{g:,.0f}m**　{mk.travel(g)}")
        else:
            out.append(f"> ⚪ 흰 원 **안** · 가장자리까지 여유 {-g:,.0f}m")
    return out


def _icon_lines(det: Detection, icons, me) -> list[str]:
    out = []
    for ic in icons:
        if ic is me:
            continue
        q = (ic.x, ic.y)
        s = f"> **{ic.label}** {ic.who} {ic.kind_ko}"
        if me is not None:
            d = mk.dist_m((me.x, me.y), q)
            s += f" · **{d:,.0f}m**　{mk.travel(d)}"
        if det.white is not None:
            g = mk.zone_gap_m(q, det.white)
            s += "　(흰 원 " + ("안)" if g <= 0 else f"밖 {g:,.0f}m)")
        out.append(s)
    return out


def _secret_lines(det: Detection, me, near) -> list[str]:
    m = maps.MAPS[det.map_key]
    total = len(secret.rooms(det.map_key))
    if total == 0:
        return ["", f"ℹ️ {m.ko} 비밀의 방 위치가 아직 등록되지 않았어요. (assets/secret_rooms.json)"]
    if me is None:
        return []
    out = ["", f"**🔑 가까운 비밀의 방** (등록 {total}곳 중)"]
    medal = {0: "🥇", 1: "🥈", 2: "🥉"}
    for i, (r, d) in enumerate(near):
        out.append(f"> {medal.get(i, '·')} **{d:,.0f}m** — {r.no}번 ({r.name})")
        out.append(f"> 　 {mk.travel(d)}")
    return out


def format_text(det: Detection, rec: Recommendation | None, me=None, icons=(),
                my_color: str | None = None, want_spots: bool = True,
                want_secret: bool = False, near=(), me_car=None, spot_cars=None) -> str:
    if det.map_key is None:
        return "⚠️ " + " ".join(det.notes or ["인식 실패"])
    m = maps.MAPS[det.map_key]
    head = f"### 🗺️ {m.ko}"
    if det.white is not None and rec and rec.phase_guess:
        head += f" · {rec.phase_guess}페이즈"
    lines = [head]
    if det.white is not None:
        lines.append(f"흰 원 반경 **{det.white.r / 100:,.0f}m**")

    # 내 위치
    if me is not None:
        lines += ["", f"**🙋 내 위치 — {me.label}** ({me.who} {me.kind_ko})"]
        lines += _zone_lines(det, me)
        if me_car:
            v, d = me_car
            lines.append(f"> 🚗 가장 가까운 고정 차량 **{v.name}** **{d:,.0f}m**　🏃 {d / mk.RUN_MPS:,.0f}초")
    elif icons:
        if my_color in mk.TEAM_COLORS:
            why = f"{mk.TEAM_COLORS.index(my_color) + 1}번 아이콘이 없거나 여러 개라"
        elif my_color:
            why = f"{my_color} 아이콘이 없거나 여러 개라"
        else:
            why = "내 번호를 고르지 않아"
        lines += ["", f"❔ {why} 내 위치를 정하지 못했어요.", "**👇 아래 버튼에서 내 아이콘을 눌러 주세요.**"]

    # 다른 아이콘(핑·팀원)
    others = [] if want_secret else _icon_lines(det, icons, me)
    if others:
        lines += ["", "**📍 핑 · 팀원**"] + others
    if not icons and not want_spots:
        lines += ["", "ℹ️ 지도 위 아이콘(내 위치·핑)을 찾지 못했어요."]
    if want_secret:
        lines += _secret_lines(det, me, near)

    # 꿀자리
    if want_spots:
        lines.append("")
        if det.white is None:
            lines.append("ℹ️ 흰 원(다음 자기장)이 안 보여 꿀자리 추천은 생략했어요.")
        elif not rec or not rec.spots:
            lines.append("ℹ️ " + (rec.message if rec else "추천 불가"))
        else:
            medal = {1: "🥇", 2: "🥈", 3: "🥉", 4: "4️⃣", 5: "5️⃣", 6: "6️⃣"}

            def spot_lines(s):
                kind = terrain.kind_ko(s.kind)
                tag = f"　{kind}" + (f" ({s.kind_note})" if s.kind_note else "") if kind else ""
                out = [f"> {medal.get(s.rank, s.rank)} **{s.name}**{tag}"]
                if me is not None:
                    d = mk.dist_m((me.x, me.y), (s.x, s.y))
                    out.append(f"> 　 나에게서 **{d:,.0f}m**　{mk.travel(d)}")
                if spot_cars and spot_cars.get(s.rank):
                    v, d = spot_cars[s.rank]
                    out.append(f"> 　 🚗 근처 고정 차량 {v.name} {d:,.0f}m")
                out.append(f"> 　 선점 {pct(s.usage)} · TOP5 {pct(s.top5_rate)} · "
                           f"생존 {pct(s.survive_rate)} · {s.n_matches}경기")
                return out

            lines.append("**🏆 프로 꿀자리 TOP 3**")
            for s in rec.spots:
                lines += spot_lines(s)
            lines.append(f"-# 근거: 비슷한 자기장 {rec.n_similar_matches}경기 · "
                         f"{rec.n_similar_samples}개 팀 위치")
    return "\n".join(lines)


SPOT_CAR_MAX_M = 1000   # 꿀자리에서 이보다 먼 차량은 안내하지 않음


def compose(res: Result, store: Store | None, me: mk.Marker | None) -> Result:
    """내 위치(me)를 정해 거리·추천·그림을 다시 만든다 (빠름). flight 모드에선 me = 목적지 핑."""
    if res.mode == "flight":
        return _compose_flight(res, me)
    if res.mode == "vehicle":
        return _compose_vehicle(res, me)
    det = res.detection
    rec = None
    if res.want_spots and det.white is not None and store is not None:
        rec = recommend(store, det.map_key, det.white.x, det.white.y, det.white.r,
                        me=(me.x, me.y) if me else None)
    near, rooms = [], []
    if res.want_secret:
        if me is not None:
            near = secret.nearest(det.map_key, me.x, me.y, 3)
            rooms = [(r.x, r.y, r.no, d) for r, d in near]
        else:   # 내 위치를 모르면 화면 근처 방을 모두 보여 준다
            rooms = [(r.x, r.y, r.no, None) for r in secret.rooms(det.map_key)]
    # 고정 차량: 내 위치에서 가장 가까운 것 + 꿀자리마다 가까운 것
    me_car, spot_cars, cars = None, {}, {}
    if not res.want_secret:
        if me is not None:
            nn = vh.nearest(det.map_key, me.x, me.y, 1)
            if nn:
                me_car = nn[0]
                cars[nn[0][0].no] = (nn[0][0].x, nn[0][0].y, nn[0][1])
        for sp in (rec.spots if rec else ()):
            nn = vh.nearest(det.map_key, sp.x, sp.y, 1)
            if nn and nn[0][1] <= SPOT_CAR_MAX_M:
                spot_cars[sp.rank] = nn[0]
                cars.setdefault(nn[0][0].no, (nn[0][0].x, nn[0][0].y, None))
    others = [] if res.want_secret else [i for i in res.icons if i is not me]
    draw = [(i.x, i.y, i.color, mk.dist_m((me.x, me.y), (i.x, i.y)) if me else 0, i.label) for i in others]
    png = render(det.map_key, None if res.want_secret else det.white, None if res.want_secret else det.blue,
                 rec.spots if rec else (), (me.x, me.y) if me else None, draw,
                 me_label=me.label if me else None, rooms=rooms, bg=res.bg, bg_img=res.bg_img, cars=list(cars.values()))
    text = format_text(det, rec, me, res.icons, res.my_color, res.want_spots, res.want_secret, near,
                       me_car, spot_cars)
    return replace(res, bg_img=None, rec=rec, image_png=png, text=text, me=me)


def _ask_icon_lines(res: Result, what: str) -> list[str]:
    if not res.icons:
        return ["", "ℹ️ 지도 위 아이콘(" + what + ")을 찾지 못했어요."]
    if res.my_color in mk.TEAM_COLORS:
        why = f"{mk.TEAM_COLORS.index(res.my_color) + 1}번 아이콘이 없거나 여러 개라"
    else:
        why = "내 번호를 고르지 않아"
    return ["", f"❔ {why} {what}를 정하지 못했어요.", f"**👇 아래 버튼에서 {what} 아이콘을 눌러 주세요.**"]


def _compose_vehicle(res: Result, me) -> Result:
    """/차량: 내 위치에서 가까운 고정 차량 3곳."""
    det = res.detection
    m = maps.MAPS[det.map_key]
    lines = [f"### 🚗 {m.ko} · 고정 차량"]
    if me is not None:
        near = vh.nearest(det.map_key, me.x, me.y, 3)
        cars = [(v.x, v.y, d) for v, d in near]
        lines += ["", f"**🙋 내 위치 — {me.label}** ({me.who} {me.kind_ko})", "", "**🚗 가까운 고정 차량**"]
        medal = {0: "🥇", 1: "🥈", 2: "🥉"}
        for i, (v, d) in enumerate(near):
            w = vh.where(det.map_key, v)
            lines.append(f"> {medal.get(i, '·')} **{d:,.0f}m** — {v.name}" + (f" ({w})" if w else ""))
            lines.append(f"> 　 🏃 {d / mk.RUN_MPS:,.0f}초")
        cars = [(v.x, v.y, d, str(i + 1)) for i, (v, d) in enumerate(near)]
        if not near:
            lines.append(f"ℹ️ {m.ko} 고정 차량 위치가 등록되지 않았어요.")
    else:
        cars = [(v.x, v.y, None) for v in vh.all_(det.map_key)]
        lines += _ask_icon_lines(res, "내 위치")
    lines.append("-# 매 판 100% 생기는 자리 · 지도 아이콘은 차 종류와 상관없이 🚗 하나로 표시")
    png = render(det.map_key, None, None, (), (me.x, me.y) if me else None, (),
                 me_label=me.label if me else None, bg=res.bg, bg_img=res.bg_img, cars=cars)
    return replace(res, bg_img=None, image_png=png, text="\n".join(lines), me=me)


def _compose_flight(res: Result, target) -> Result:
    """/낙하: 비행기 경로 + 목적지 핑 → 점프 지점, 못 가면 고정 차량 경유."""
    det = res.detection
    m = maps.MAPS[det.map_key]
    lines = [f"### ✈️ {m.ko} · 낙하 계획"]
    if res.flight_line is None:
        lines += ["", "⚠️ 지도에서 **비행기 경로(흰 점선)**를 찾지 못했어요.",
                  "> 비행기 안이나 대기실에서 경로가 보이는 **전체 지도(M)** 화면을 찍어 주세요."]
        png = render(det.map_key, None, None, (), None, (), bg=res.bg, bg_img=res.bg_img)
        return replace(res, bg_img=None, image_png=png, text="\n".join(lines), me=target)
    if target is None:
        if res.icons and not any(i.pointed for i in res.icons):
            found = ", ".join(f"{i.label}({i.who} {i.kind_ko})" for i in res.icons[:4])
            lines += ["", "❔ 지도에서 **목적지 핑(아래가 뾰족한 아이콘)**을 찾지 못했어요.",
                      f"> 찾은 아이콘: {found} — 동그란 아이콘은 내 위치라 목적지로 쓰지 않아요.",
                      "> 가고 싶은 곳에 핑을 찍고 다시 찍어 주세요. 핑이 화면 맨 아래·구석 UI 근처면 지도를 옮겨 주세요.",
                      "**👇 그래도 이 중 하나로 계산하려면 아래 버튼을 눌러 주세요.**"]
        else:
            lines += _ask_icon_lines(res, "목적지")
        fl_draw = None
    else:
        plan = fl.make_plan(det.map_key, res.flight_line, (target.x, target.y))
        lines += [""] + fl.plan_lines(plan, det.map_key, f"{target.label} ({target.who} {target.kind_ko})")
        early = plan.status in ("fast", "mid")
        if plan.status != "far":
            route = [[plan.jump[0], plan.target]] if plan.status == "glide" or plan.directed else []
        elif plan.cars:
            o = plan.cars[0]
            route = [[(o.vehicle.x, o.vehicle.y), plan.target]] if o.jump_r and not plan.directed \
                else [[o.jump, (o.vehicle.x, o.vehicle.y), plan.target]]
        else:
            route = [[plan.foot, plan.land, plan.target]]
        fl_draw = {"line": plan.line, "fast_m": plan.fast_m, "max_m": plan.max_m, "target": plan.target,
                   "drop_m": fl.DROP_M if early else 0,
                   # 600m/900m 점프: 비행 방향을 몰라도 '이 원에 비행기가 들어오는 순간'이 가장 먼저 내릴 수 있는 때
                   "jump_r": (plan.fast_m if plan.status == "fast" else plan.mid_m) if early and not plan.directed
                   else plan.cars[0].jump_r if plan.status == "far" and plan.cars and not plan.directed else 0,
                   "jump_c": (plan.cars[0].vehicle.x, plan.cars[0].vehicle.y) if plan.status == "far" and plan.cars
                   else plan.target,
                   "dir": plan.directed,
                   "jump": plan.jump if early and plan.directed else [] if early else ([] if plan.cars[0].jump_r and not plan.directed else [plan.cars[0].jump])
                   if plan.status == "far" and plan.cars else [plan.foot],
                   "route": route}
        cars_draw = [(o.vehicle.x, o.vehicle.y, None, str(i + 1)) for i, o in enumerate(plan.cars)]
    if fl_draw is None:     # 목적지 미정: 경로와 아이콘만
        draw = [(i.x, i.y, i.color, 0, i.label) for i in res.icons]
        png = render(det.map_key, None, None, (), None, draw, bg=res.bg, bg_img=res.bg_img)
    else:
        png = render(det.map_key, None, None, (), None, (), bg=res.bg, bg_img=res.bg_img, cars=cars_draw, flight=fl_draw)
    return replace(res, bg_img=None, image_png=png, text="\n".join(lines), me=target)


BG_MAX = 1600   # 결과 그림 배경으로 보관할 스크린샷 크기 (긴 변)


def _background(shot: np.ndarray, M: np.ndarray):
    """스크린샷을 JPEG 로 작게 보관 (+ 지도 px → 보관 이미지 px 변환). 버튼으로 다시 그릴 때도 씀."""
    s = min(1.0, BG_MAX / max(shot.shape[:2]))
    small = cv2.resize(shot, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else shot
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None, None
    A = cv2.invertAffineTransform(np.asarray(M, np.float64)) * s
    hud = [tuple(int(v * s) for v in r) for r in mk.hud_rects(shot.shape)]   # 결과 그림에선 UI 를 가림
    return (jpg.tobytes(), A, hud), small


MAX_PIXELS = int(os.environ.get("ZB_MAX_PIXELS", 3840 * 2400))   # 풀었을 때 이보다 크면 거절 (메모리 보호)


def image_size(b: bytes) -> tuple[str, int, int] | None:
    """파일 머리만 읽어 (형식, 가로, 세로). 모르는 형식이면 None. 이미지를 풀지 않으므로 메모리를 안 씀."""
    try:
        if b[:8] == b"\x89PNG\r\n\x1a\n":
            return "png", int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")
        if b[:2] == b"\xff\xd8":
            i = 2
            while i + 9 < len(b):
                if b[i] != 0xFF:
                    i += 1
                    continue
                m = b[i + 1]
                if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7 or m == 0xFF:
                    i += 1 if m == 0xFF else 2
                    continue
                if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    return "jpg", int.from_bytes(b[i + 7:i + 9], "big"), int.from_bytes(b[i + 5:i + 7], "big")
                i += 2 + int.from_bytes(b[i + 2:i + 4], "big")
            return None
        if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
            c = b[12:16]
            if c == b"VP8X":
                return "webp", int.from_bytes(b[24:27], "little") + 1, int.from_bytes(b[27:30], "little") + 1
            if c == b"VP8L":
                v = int.from_bytes(b[21:25], "little")
                return "webp", (v & 0x3FFF) + 1, ((v >> 14) & 0x3FFF) + 1
            if c == b"VP8 ":
                return "webp", int.from_bytes(b[26:28], "little") & 0x3FFF, int.from_bytes(b[28:30], "little") & 0x3FFF
        if b[:2] == b"BM":
            return "bmp", abs(int.from_bytes(b[18:22], "little", signed=True)), \
                abs(int.from_bytes(b[22:26], "little", signed=True))
    except (IndexError, ValueError):
        return None
    return None


def decode(image_bytes: bytes) -> tuple[np.ndarray | None, str]:
    """안전하게 이미지 풀기 → (이미지 또는 None, 실패 이유).
    너무 큰 이미지는 풀기 전에 거절하거나 (JPEG 는) 줄여서 푼다 → 256MB 메모리 보호."""
    if not image_bytes:
        return None, "이미지를 읽을 수 없습니다."
    info = image_size(image_bytes)
    flag = cv2.IMREAD_COLOR
    if info:
        fmt, w, h = info
        if not (0 < w <= 30000 and 0 < h <= 30000):   # 머리가 깨진 파일
            return None, "이미지를 읽을 수 없습니다."
        if fmt == "jpg":       # JPEG 은 푸는 단계에서 1/2·1/4·1/8 로 줄일 수 있음 (메모리 거의 안 씀)
            for k, f in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4),
                         (2, cv2.IMREAD_REDUCED_COLOR_2)):
                if max(w, h) / k >= WORK_MAX:
                    flag, w, h = f, w // k, h // k
                    break
        if w * h > MAX_PIXELS:
            return None, f"이미지가 너무 큽니다 ({info[1]}x{info[2]}). 4K 이하 스크린샷으로 올려 주세요."
    try:
        shot = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), flag)
    except cv2.error:
        shot = None
    if shot is None:
        return None, "이미지를 읽을 수 없습니다. (PNG·JPG 스크린샷을 올려 주세요)"
    if shot.shape[0] * shot.shape[1] > MAX_PIXELS * 2:   # 머리를 못 읽은 형식인데 너무 큼
        return None, "이미지가 너무 큽니다. 4K 이하 스크린샷으로 올려 주세요."
    return shot, ""


def analyze(image_bytes: bytes, store: Store | None, map_hint: str | None = None,
            my_color: str | None = None, want_spots: bool = True, want_secret: bool = False,
            mode: str = "") -> Result:
    shot, why = decode(image_bytes)
    if shot is None:
        det = Detection(None, notes=[why])
        return Result(det, None, None, format_text(det, None))
    shot, _ = shrink(shot)
    mi = maps.resolve(map_hint)
    det = detect(shot, mi.key if mi else None, keep_ref=True)
    if det.map_key is None:
        return Result(det, None, None, format_text(det, None))

    rings = [c.px for c in (det.white, det.blue) if c is not None]
    icons = mk.find_markers(shot, rings, det.ref_warp)
    line = fl.find_line(shot, det.ref_warp, det.transform, det.map_key, rings, mk.hud_rects(shot.shape)) \
        if mode == "flight" else None
    det.ref_warp = None
    bg, bg_img = _background(shot, det.transform)
    del shot
    mk.attach_world(icons, det.map_key, det.transform)
    my_color = mk.normalize_color(my_color)
    spots = want_spots and not want_secret and not mode
    base = Result(det, None, None, "", icons, None, spots, my_color, want_secret, bg, mode, line, bg_img)
    pick = mk.pick_target(icons, my_color) if mode == "flight" else mk.pick_me(icons, my_color)
    return compose(base, store, pick)


def secret_overview(map_key: str) -> Result:
    """이미지 없이 맵만 골랐을 때: 그 맵의 비밀의 방 전체 지도."""
    m = maps.MAPS[map_key]
    rs = secret.rooms(map_key)
    det = Detection(map_key)
    if not rs:
        return Result(det, None, None, f"ℹ️ {m.ko} 비밀의 방 위치가 아직 등록되지 않았어요. (assets/secret_rooms.json)")
    png = render(map_key, rooms=[(r.x, r.y, r.no, None) for r in rs], out_size=1000)
    lines = [f"### 🔑 {m.ko} 비밀의 방 {len(rs)}곳"]
    lines += [f"> **{r.no}번** {r.name}" for r in rs]
    lines.append("-# 지도 스크린샷을 같이 올리면 내 위치에서 가장 가까운 곳을 알려 드려요.")
    return Result(det, None, png, "\n".join(lines), want_spots=False, want_secret=True)


def vehicle_overview(map_key: str) -> Result:
    """이미지 없이 맵만 골랐을 때: 그 맵의 고정 차량 전체 지도."""
    m = maps.MAPS[map_key]
    vs = vh.all_(map_key, "land")
    det = Detection(map_key)
    if not vs:
        return Result(det, None, None, f"ℹ️ {m.ko} 고정 차량 위치가 아직 등록되지 않았어요.", want_spots=False,
                      mode="vehicle")
    png = render(map_key, cars=[(v.x, v.y, None) for v in vs], out_size=1000)
    count: dict = {}
    for v in vs:
        count[v.name] = count.get(v.name, 0) + 1
    boats, gliders = len(vh.all_(map_key, "water")), len(vh.all_(map_key, "air"))
    lines = [f"### 🚗 {m.ko} 고정 차량 {len(vs)}곳",
             "> " + " · ".join(f"**{n}** {c}곳" for n, c in count.items())]
    extra = [f"보트 {boats}곳" for _ in [0] if boats] + [f"글라이더 {gliders}곳" for _ in [0] if gliders]
    if extra:
        lines.append("> 그 밖에 " + " · ".join(extra) + " (지도에는 차량만 표시)")
    lines.append("-# 매 판 100% 생기는 자리. 지도 스크린샷을 같이 올리면 내 위치에서 가까운 곳을 알려 드려요.")
    return Result(det, None, png, "\n".join(lines), want_spots=False, mode="vehicle")
