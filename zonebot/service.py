"""스크린샷 한 장 → 인식 + 추천 + 거리 계산 + 결과 이미지 (봇/CLI 공용).

analyze()  : 무거운 단계 (지도 대조, 원·아이콘 인식) — 한 번만
compose()  : 가벼운 단계 (내 위치 기준 거리, 추천, 그림) — '내 아이콘' 버튼을 누를 때마다 다시
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import maps
from . import markers as mk
from . import secret
from .db import Store
from .detect import Detection, detect, shrink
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
                want_secret: bool = False, near=()) -> str:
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
            lines.append("**🏆 프로 꿀자리 TOP 3**")
            medal = {1: "🥇", 2: "🥈", 3: "🥉"}
            for s in rec.spots:
                lines.append(f"> {medal.get(s.rank, s.rank)} **{s.name}**")
                if me is not None:
                    d = mk.dist_m((me.x, me.y), (s.x, s.y))
                    lines.append(f"> 　 나에게서 **{d:,.0f}m**　{mk.travel(d)}")
                lines.append(f"> 　 선점 {pct(s.usage)} · TOP5 {pct(s.top5_rate)} · "
                             f"생존 {pct(s.survive_rate)} · {s.n_matches}경기")
            lines.append(f"-# 근거: 비슷한 자기장 {rec.n_similar_matches}경기 · "
                         f"{rec.n_similar_samples}개 팀 위치")
    return "\n".join(lines)


def compose(res: Result, store: Store | None, me: mk.Marker | None) -> Result:
    """내 위치(me)를 정해 거리·추천·그림을 다시 만든다 (빠름)."""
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
    others = [] if res.want_secret else [i for i in res.icons if i is not me]
    draw = [(i.x, i.y, i.color, mk.dist_m((me.x, me.y), (i.x, i.y)) if me else 0, i.label) for i in others]
    png = render(det.map_key, None if res.want_secret else det.white, None if res.want_secret else det.blue,
                 rec.spots if rec else (), (me.x, me.y) if me else None, draw,
                 me_label=me.label if me else None, rooms=rooms, bg=res.bg)
    text = format_text(det, rec, me, res.icons, res.my_color, res.want_spots, res.want_secret, near)
    return Result(det, rec, png, text, res.icons, me, res.want_spots, res.my_color, res.want_secret, res.bg)


BG_MAX = 1600   # 결과 그림 배경으로 보관할 스크린샷 크기 (긴 변)


def _background(shot: np.ndarray, M: np.ndarray):
    """스크린샷을 JPEG 로 작게 보관 (+ 지도 px → 보관 이미지 px 변환). 버튼으로 다시 그릴 때도 씀."""
    s = min(1.0, BG_MAX / max(shot.shape[:2]))
    small = cv2.resize(shot, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else shot
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    A = cv2.invertAffineTransform(np.asarray(M, np.float64)) * s
    hud = [tuple(int(v * s) for v in r) for r in mk.hud_rects(shot.shape)]   # 결과 그림에선 UI 를 가림
    return jpg.tobytes(), A, hud


def analyze(image_bytes: bytes, store: Store | None, map_hint: str | None = None,
            my_color: str | None = None, want_spots: bool = True, want_secret: bool = False) -> Result:
    arr = np.frombuffer(image_bytes, np.uint8)
    shot = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    del arr
    if shot is None:
        det = Detection(None, notes=["이미지를 읽을 수 없습니다."])
        return Result(det, None, None, format_text(det, None))
    shot, _ = shrink(shot)
    mi = maps.resolve(map_hint)
    det = detect(shot, mi.key if mi else None, keep_ref=True)
    if det.map_key is None:
        return Result(det, None, None, format_text(det, None))

    rings = [c.px for c in (det.white, det.blue) if c is not None]
    icons = mk.find_markers(shot, rings, det.ref_warp)
    det.ref_warp = None
    bg = _background(shot, det.transform)
    del shot
    mk.attach_world(icons, det.map_key, det.transform)
    my_color = mk.normalize_color(my_color)
    base = Result(det, None, None, "", icons, None, want_spots and not want_secret, my_color, want_secret, bg)
    return compose(base, store, mk.pick_me(icons, my_color))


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
