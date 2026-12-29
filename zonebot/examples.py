"""수집 DB 에서 '집보다 지형(능선·단차·야지)을 추천하는 흰 원' 찾기.

    python -m zonebot terrain-examples [--map 에란겔] [--top 3] [--out data/examples]

과거 경기의 실제 흰 원마다 봇 추천을 돌려 보고,
1) 페이즈별로 1순위가 건물/지형인 비율 요약
2) 지형 자리가 1순위(또는 TOP 3)로 나온 흰 원 예시를 그림으로 저장한다.
"""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from . import maps, terrain
from .db import Store
from .detect import Circle
from .recommend import recommend
from .render import render

TERRAIN_KINDS = {"ridge", "step", "open", "terrain"}


def circles(store: Store, map_key: str, per_phase: int, seed: int = 0):
    """실제 경기에 나온 흰 원 (페이즈마다 per_phase 개, 비슷한 원은 하나만)."""
    rows = store.conn.execute(
        "SELECT DISTINCT match_id, phase, wx, wy, wr FROM samples WHERE map_key=? AND wr > 0", (map_key,)).fetchall()
    by_phase = defaultdict(dict)
    for r in rows:
        key = (round(r["wx"] / 5000), round(r["wy"] / 5000), round(r["wr"] / 5000))
        by_phase[r["phase"]].setdefault(key, (r["phase"], r["wx"], r["wy"], r["wr"]))
    rnd = random.Random(seed)
    out = []
    for ph in sorted(by_phase):
        c = list(by_phase[ph].values())
        rnd.shuffle(c)
        out += c[:per_phase]
    return out


def scan(store: Store, map_keys, per_phase: int = 40):
    """→ (요약 {(맵, 페이즈): [원 수, 1순위 지형 수, TOP3 지형 포함 수]}, 예시 후보 목록)"""
    summary = defaultdict(lambda: [0, 0, 0])
    found = []
    for key in map_keys:
        for ph, wx, wy, wr in circles(store, key, per_phase):
            rec = recommend(store, key, wx, wy, wr)
            if not rec.spots:
                continue
            s = summary[(key, ph)]
            s[0] += 1
            kinds = [sp.kind for sp in rec.spots]
            top1 = kinds[0] in TERRAIN_KINDS
            any3 = any(k in TERRAIN_KINDS for k in kinds)
            s[1] += top1
            s[2] += any3
            if any3:
                best = min(i for i, k in enumerate(kinds) if k in TERRAIN_KINDS)
                sp = rec.spots[best]
                found.append(dict(key=key, phase=ph, wx=wx, wy=wy, wr=wr, rec=rec, best=best,
                                  n=sp.n_matches, score=(best, -sp.n_matches * sp.usage)))
    return summary, found


def pick(found, top: int):
    """1순위 지형 → TOP3 지형 순, 맵·페이즈가 겹치지 않게."""
    # 근거가 탄탄한 것(지형 자리에 6경기 이상)을 먼저, 그다음 나머지
    found = sorted(found, key=lambda f: (f["n"] < 6, not 3 <= f["phase"] <= 6) + f["score"])
    out, used = [], set()
    for f in found:
        if (f["key"], f["phase"]) in used or any(o["key"] == f["key"] for o in out):
            continue
        out.append(f)
        used.add((f["key"], f["phase"]))
        if len(out) >= top:
            break
    return out


def run(store: Store, map_key: str | None, top: int, out_dir: str, per_phase: int = 40) -> str:
    keys = [map_key] if map_key else list(maps.MAPS)
    summary, found = scan(store, keys, per_phase)
    lines = ["## 페이즈별: 추천 1순위가 지형(건물 밖)인 흰 원 비율"]
    for key in keys:
        parts = []
        for (k, ph), (n, t1, t3) in sorted(summary.items()):
            if k == key and n:
                parts.append(f"{ph}페 {t1 * 100 // n}% (TOP3 포함 {t3 * 100 // n}%)")
        if parts:
            lines.append(f"- {maps.MAPS[key].ko}: " + " · ".join(parts))
    has_h = any((terrain.TERRAIN_DIR / f"{k}.npz").exists() for k in keys)
    if not has_h:
        lines.append("- ※ data/terrain 높이 파일이 없어 능선·단차 구분 없이 '지형(건물 밖)'으로만 셌어요.")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    lines.append("")
    lines.append("## 예시")
    for i, f in enumerate(pick(found, top), 1):
        m = maps.MAPS[f["key"]]
        rec = f["rec"]
        lines.append(f"### 예시 {i}: {m.ko} {f['phase']}페이즈 · 흰 원 반경 {f['wr'] / 100:,.0f}m "
                     f"(중심 {f['wx'] / 100:,.0f}, {f['wy'] / 100:,.0f} m)")
        for sp in rec.spots + rec.terrain_spots:
            note = f" ({sp.kind_note})" if sp.kind_note else ""
            lines.append(f"- {sp.rank}. {sp.name} — {terrain.kind_ko(sp.kind)}{note} · 선점 {sp.usage * 100:.0f}% · "
                         f"TOP5 {sp.top5_rate * 100:.0f}% · {sp.n_matches}경기")
        png = render(f["key"], Circle(f["wx"], f["wy"], f["wr"]), None, rec.spots + rec.terrain_spots)
        p = Path(out_dir) / f"example{i}_{f['key']}_p{f['phase']}.jpg"
        p.write_bytes(png)
        lines.append(f"- 그림: {p}")
    if not found:
        lines.append("지형 자리가 TOP 3 에 든 흰 원이 없어요.")
    return "\n".join(lines)
