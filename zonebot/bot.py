"""디스코드 봇.

- /자기장 [이미지] [맵]      : 스크린샷 분석 → 꿀자리 1~3순위
- 자동 채널(ZB_AUTO_CHANNELS)에 이미지를 올리면 바로 분석
- /자리이름 [맵] [x m] [y m] [이름] : 자리 이름 등록 (서버 관리 권한)
- /데이터                    : 수집 현황
"""
from __future__ import annotations

import asyncio
import gc
import io
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import discord
from discord import app_commands

from . import maps
from .db import Store
from .service import analyze

log = logging.getLogger("zonebot.bot")
DB_PATH = os.environ.get("ZB_DB", "data/zonebot.db")
AUTO_CHANNELS = {int(c) for c in os.environ.get("ZB_AUTO_CHANNELS", "").split(",") if c.strip()}
MAX_BYTES = 10 * 1024 * 1024

MAP_CHOICES = [app_commands.Choice(name=m.ko, value=m.key) for m in maps.MAPS.values()]


MAX_QUEUE = int(os.environ.get("ZB_MAX_QUEUE", 3))   # 대기열 최대 길이 (분석 중 1건 + 대기)
_slot = asyncio.Semaphore(1)                          # 메모리 보호: 분석은 한 번에 1건만
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zone")  # 항상 같은 스레드 → 메모리 재사용
_pending = 0


def _run(image: bytes, map_key: str | None):
    try:
        return analyze(image, Store(DB_PATH), map_key)
    finally:
        gc.collect()


async def _analyze_and_reply(send, image: bytes, map_key: str | None):
    global _pending
    if _pending >= MAX_QUEUE:
        await send(content="⏳ 지금 분석 요청이 많습니다. 잠시 후 다시 올려 주세요.")
        return
    _pending += 1
    try:
        async with _slot:
            res = await asyncio.get_running_loop().run_in_executor(_worker, _run, image, map_key)
    finally:
        _pending -= 1
    files = [discord.File(io.BytesIO(res.image_png), "zone.png")] if res.image_png else []
    await send(content=res.text[:1990], files=files)


class ZoneBot(discord.Client):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = bool(AUTO_CHANNELS)
        super().__init__(intents=intents)
        self.tree = app_commands.CommandTree(self)

    async def setup_hook(self):
        guild_id = os.environ.get("DISCORD_GUILD_ID")
        if guild_id:
            g = discord.Object(int(guild_id))
            self.tree.copy_global_to(guild=g)
            await self.tree.sync(guild=g)      # 테스트 서버는 즉시 반영
        else:
            await self.tree.sync()

    async def on_ready(self):
        log.info("로그인: %s", self.user)

    async def on_message(self, msg: discord.Message):
        if msg.author.bot or msg.channel.id not in AUTO_CHANNELS:
            return
        att = next((a for a in msg.attachments
                    if (a.content_type or "").startswith("image/") and a.size <= MAX_BYTES), None)
        if not att:
            return
        hint = maps.resolve(msg.content.split()[0]) if msg.content.strip() else None
        async with msg.channel.typing():
            data = await att.read()
            await _analyze_and_reply(lambda **kw: msg.reply(**kw), data, hint.key if hint else None)


bot = ZoneBot()


@bot.tree.command(name="자기장", description="전체 지도(M) 스크린샷으로 프로 꿀자리 1~3순위를 알려줍니다")
@app_commands.describe(이미지="전체 지도 화면 스크린샷", 맵="자동 인식이 틀릴 때만 선택")
@app_commands.choices(맵=MAP_CHOICES)
async def zone_cmd(inter: discord.Interaction, 이미지: discord.Attachment,
                   맵: app_commands.Choice[str] | None = None):
    if not (이미지.content_type or "").startswith("image/") or 이미지.size > MAX_BYTES:
        await inter.response.send_message("이미지 파일(10MB 이하)을 올려 주세요.", ephemeral=True)
        return
    await inter.response.defer(thinking=True)
    data = await 이미지.read()
    await _analyze_and_reply(inter.followup.send, data, 맵.value if 맵 else None)


@bot.tree.command(name="자리이름", description="꿀자리에 이름을 붙입니다 (좌표 단위: m)")
@app_commands.choices(맵=MAP_CHOICES)
@app_commands.default_permissions(manage_guild=True)
async def name_cmd(inter: discord.Interaction, 맵: app_commands.Choice[str], x: float, y: float,
                   이름: str, 반경: float = 60.0):
    Store(DB_PATH).add_spot_name(맵.value, x * 100, y * 100, 이름, 반경 * 100)
    await inter.response.send_message(f"✅ {맵.name} ({x:.0f}m, {y:.0f}m) → **{이름}**", ephemeral=True)


@bot.tree.command(name="데이터", description="수집된 경기 데이터 현황")
async def stats_cmd(inter: discord.Interaction):
    rows = Store(DB_PATH).stats()
    if not rows:
        await inter.response.send_message("아직 수집된 데이터가 없습니다.")
        return
    lines = [f"- {maps.MAPS[r['map_key']].ko if r['map_key'] in maps.MAPS else r['map_key']} · "
             f"{r['source']}: {r['matches']}경기 / {r['samples'] or 0}샘플" for r in rows]
    await inter.response.send_message("\n".join(lines))


def run():
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        raise SystemExit("DISCORD_TOKEN 이 없습니다 (.env 확인)")
    bot.run(token, log_handler=None)
