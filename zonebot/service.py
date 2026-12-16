"""스크린샷 한 장 → 인식 + 추천 + 결과 이미지 (봇/CLI 공용)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import maps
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


def pct(v: float) -> str:
    return f"{v * 100:.0f}%"


def format_text(det: Detection, rec: Recommendation | None) -> str:
    if det.map_key is None or det.white is None:
        return "⚠️ " + " ".join(det.notes or ["인식 실패"])
    m = maps.MAPS[det.map_key]
    w = det.white
    lines = [f"🗺️ **{m.ko}** · 흰 원 반경 약 **{w.r / 100:,.0f}m**"
             + (f" · 추정 {rec.phase_guess}페이즈" if rec and rec.phase_guess else "")]
    if not rec or not rec.spots:
        lines.append("ℹ️ " + (rec.message if rec else "추천 불가"))
        return "\n".join(lines)
    medal = {1: "🥇", 2: "🥈", 3: "🥉"}
    for s in rec.spots:
        extra = f" · 내 위치에서 {s.detour_m:,}m" if s.detour_m is not None else ""
        lines.append(
            f"{medal.get(s.rank, s.rank)} **{s.name}**\n"
            f"　선점률 {pct(s.usage)} · TOP5 {pct(s.top5_rate)} · 다음 자기장 생존 {pct(s.survive_rate)}"
            f" · {s.n_matches}경기/{s.n_teams}팀{extra}")
    lines.append(f"_근거: 비슷한 자기장 {rec.n_similar_matches}경기 {rec.n_similar_samples}개 팀 위치_")
    return "\n".join(lines)


def analyze(image_bytes: bytes, store: Store, map_hint: str | None = None,
            me_px: tuple[float, float] | None = None) -> Result:
    arr = np.frombuffer(image_bytes, np.uint8)
    shot = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if shot is None:
        det = Detection(None, notes=["이미지를 읽을 수 없습니다."])
        return Result(det, None, None, format_text(det, None))
    del arr
    shot, scale = shrink(shot)
    mi = maps.resolve(map_hint)
    det = detect(shot, mi.key if mi else None)
    del shot
    if det.map_key is None or det.white is None:
        return Result(det, None, None, format_text(det, None))
    me = None
    if me_px is not None and det.transform is not None:
        p = det.transform @ np.array([me_px[0] * scale, me_px[1] * scale, 1.0])
        me = maps.px_to_world(det.map_key, p[0], p[1])
    rec = recommend(store, det.map_key, det.white.x, det.white.y, det.white.r, me=me)
    png = render(det.map_key, det.white, det.blue, rec.spots, me)
    return Result(det, rec, png, format_text(det, rec))
