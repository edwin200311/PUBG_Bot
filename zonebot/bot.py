"""디스코드 봇.

- /자기장 [이미지] [내번호] [맵] : 스크린샷 분석 → 꿀자리 1~3순위 (+ 내 위치 기준 거리)
- /거리 [이미지] [내번호] [맵]   : 내 위치 ~ 핑 / 흰 원까지 거리·이동 시간
- 자동 채널(ZB_AUTO_CHANNELS)에 이미지를 올리면 바로 분석
- /비밀의방 [맵] [이미지] [내번호] : 내 위치에서 가장 가까운 비밀의 방 (이미지 없으면 맵 전체 목록)
- /자리이름 [맵] [x m] [y m] [이름] : 자리 이름 등록 (서버 관리 권한)
- /데이터                    : 수집 현황
"""
from __future__ import annotations

import asyncio
import gc
import io
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import discord
from discord import app_commands

from . import maps
from .db import Store
from .markers import normalize_color
from .service import Result, analyze, compose, secret_overview

log = logging.getLogger("zonebot.bot")
DB_PATH = os.environ.get("ZB_DB", "data/zonebot.db")
AUTO_CHANNELS = {int(c) for c in os.environ.get("ZB_AUTO_CHANNELS", "").split(",") if c.strip()}
MAX_BYTES = 10 * 1024 * 1024

MAP_CHOICES = [app_commands.Choice(name=m.ko, value=m.key) for m in maps.MAPS.values()]
NO_CHOICES = [app_commands.Choice(name=f"{i}번", value=str(i)) for i in range(1, 5)]


MAX_QUEUE = int(os.environ.get("ZB_MAX_QUEUE", 3))   # 대기열 최대 길이 (분석 중 1건 + 대기)
# 동시에 분석할 건수. 1건당 최대 약 +100MB → 256MB 요금제는 1 (2로 하면 약 230~250MB 로 강제 종료 위험),
# 512MB 이상이면 2 가능
CONCURRENCY = max(1, int(os.environ.get("ZB_CONCURRENCY", 1)))
_slot = asyncio.Semaphore(CONCURRENCY)
_worker = ThreadPoolExecutor(max_workers=CONCURRENCY, thread_name_prefix="zone")
_pending = 0
TIMEOUT = float(os.environ.get("ZB_TIMEOUT", 120))    # 분석이 이보다 오래 걸리면 포기하고 알림 (초)
# 호스팅은 CPU 가 적은데 OpenCV 가 코어 수만큼 스레드를 만들면 서로 다투며 오히려 느려진다
cv2.setNumThreads(int(os.environ.get("ZB_CV_THREADS", 2)))


def _run(image: bytes, map_key: str | None, my_color: str | None = None, want_spots: bool = True,
         want_secret: bool = False):
    global _avg_sec
    t = time.monotonic()
    try:
        return analyze(image, Store(DB_PATH), map_key, my_color, want_spots, want_secret)
    finally:
        gc.collect()
        _trim()
        dt = time.monotonic() - t
        _avg_sec = 0.7 * _avg_sec + 0.3 * dt            # 대기 안내용 평균 분석 시간
        log.info("분석 %.1f초 (%d KB), 메모리 %s", dt, len(image) // 1024, _rss())


def _recompose(res: Result, icon):
    """버튼으로 고른 아이콘 기준 다시 계산. DB 연결은 반드시 이 작업 스레드 안에서 연다 (SQLite 규칙)."""
    try:
        return compose(res, Store(DB_PATH), icon)
    finally:
        gc.collect()
        _trim()


_avg_sec = 5.0   # 처음엔 넉넉히 5초로 가정, 분석할 때마다 실제 시간으로 갱신


async def _safe_delete(msg) -> None:
    if msg is None:
        return
    try:
        await msg.delete()
    except Exception:   # 이미 지워졌거나 권한 없음
        pass


async def _safe_edit(msg, content: str) -> None:
    if msg is None:
        return
    try:
        await msg.edit(content=content)
    except Exception:
        pass


def _trim():
    """다 쓴 메모리를 OS 에 돌려준다 (리눅스). 대기 중 메모리가 계속 커지는 것 방지."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _rss() -> str:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return f"{int(line.split()[1]) // 1024}MB"
    except OSError:
        pass
    return "?"





def _file(res: Result):
    return [discord.File(io.BytesIO(res.image_png), "zone.jpg")] if res.image_png else []


class PickMeView(discord.ui.View):
    """'내 아이콘은 어느 것?' 버튼. 누르면 그 아이콘 기준으로 거리·추천을 다시 계산해 답장을 고친다."""

    def __init__(self, res: Result, owner_id: int):
        super().__init__(timeout=600)
        self.res, self.owner_id = res, owner_id
        self.message: discord.Message | None = None
        for ic in res.icons[:20]:
            btn = discord.ui.Button(label=f"{ic.label} {ic.who} {ic.kind_ko}",
                                    style=discord.ButtonStyle.primary if ic is res.me
                                    else discord.ButtonStyle.secondary)
            btn.callback = self._make_cb(ic)
            self.add_item(btn)

    def _make_cb(self, icon):
        async def cb(inter: discord.Interaction):
            if inter.user.id != self.owner_id:
                await inter.response.send_message("분석을 요청한 사람만 고를 수 있어요.", ephemeral=True)
                return
            await inter.response.defer()
            try:
                new = await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(
                    _worker, _recompose, self.res, icon), TIMEOUT)
            except Exception:
                log.exception("다시 계산 중 오류")
                await inter.followup.send("⚠️ 다시 계산하지 못했어요. 이미지를 다시 올려 주세요.", ephemeral=True)
                return
            self.res = new
            for item, ic in zip(self.children, new.icons):
                item.style = discord.ButtonStyle.primary if ic is icon else discord.ButtonStyle.secondary
            await inter.edit_original_response(content=new.text[:1990], attachments=_file(new), view=self)
        return cb

    async def on_timeout(self):
        for item in self.children:
            item.disabled = True
        if self.message:
            try:
                await self.message.edit(view=self)
            except discord.HTTPException:
                pass


async def _analyze_and_reply(send, image: bytes, map_key: str | None,
                             my_color: str | None = None, want_spots: bool = True, owner_id: int = 0,
                             want_secret: bool = False):
    """send(content=, files=, view=) → 보낸 메시지를 돌려주는 함수"""
    global _pending
    if _pending >= MAX_QUEUE:
        await send(content="⏳ 지금 분석 요청이 많습니다. 잠시 후 다시 올려 주세요.")
        return
    ahead = _pending                    # 내 앞에 있는 요청 수 (분석 중 + 대기)
    _pending += 1
    wait_msg = None
    if ahead > 0:
        eta = max(1, round(ahead * _avg_sec))
        wait_msg = await send(content=f"⏳ 다른 분석이 진행 중이라 대기 중이에요 — 앞에 **{ahead}건** "
                                      f"(약 {eta}초 뒤 시작). 순서가 되면 자동으로 답장할게요.")
    try:
        async with _slot:
            if wait_msg is not None:
                await _safe_edit(wait_msg, "🔍 내 차례예요! 분석 중…")
            fut = asyncio.get_running_loop().run_in_executor(_worker, _run, image, map_key,
                                                             my_color, want_spots, want_secret)
            res = await asyncio.wait_for(asyncio.shield(fut), TIMEOUT)
    except asyncio.TimeoutError:
        await _safe_delete(wait_msg)
        log.error("분석 시간 초과 (%.0f초)", TIMEOUT)
        await send(content=f"⌛ 분석이 {TIMEOUT:.0f}초 안에 끝나지 않았어요. 이미지를 조금 작게(전체 화면 1장) 다시 올려 주세요.")
        return
    except Exception:
        await _safe_delete(wait_msg)
        log.exception("분석 중 오류")
        await send(content="⚠️ 분석 중 오류가 났어요. 다른 스크린샷으로 다시 시도해 주세요.")
        return
    finally:
        _pending -= 1
    view = PickMeView(res, owner_id) if res.icons else None
    kwargs = {"content": res.text[:1990], "files": _file(res)}
    if view:
        kwargs["view"] = view
    msg = await send(**kwargs)
    await _safe_delete(wait_msg)          # 결과가 나오면 대기 안내는 지운다
    if view:
        view.message = msg


class ZoneBot(discord.Client):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = bool(AUTO_CHANNELS)
        super().__init__(intents=intents)
        self.tree = app_commands.CommandTree(self)

    def invite_url(self) -> str:
        # 채널 보기 + 메시지 보내기 + 링크 첨부 + 파일 첨부 + 메시지 기록 보기 = 117760
        return (f"https://discord.com/oauth2/authorize?client_id={self.application_id}"
                f"&scope=bot+applications.commands&permissions=117760")

    async def setup_hook(self):
        guild_id = (os.environ.get("DISCORD_GUILD_ID") or "").strip()
        if guild_id:
            if not guild_id.isdigit():
                log.error("DISCORD_GUILD_ID 값이 숫자가 아닙니다: %r → 서버 ID만 넣으세요", guild_id)
            else:
                g = discord.Object(int(guild_id))
                self.tree.copy_global_to(guild=g)
                try:
                    await self.tree.sync(guild=g)      # 테스트 서버는 즉시 반영
                    log.info("서버 %s 에 명령어 등록 완료", guild_id)
                    return
                except discord.Forbidden:
                    self.tree.clear_commands(guild=g)
                    log.error(
                        "서버 %s 에 명령어를 등록할 권한이 없습니다 (50001 Missing Access).\n"
                        "  1) DISCORD_GUILD_ID 가 '서버 ID'인지 확인 (채널 ID·내 사용자 ID 아님)\n"
                        "  2) 봇이 그 서버에 들어가 있는지 확인\n"
                        "  3) 아래 링크로 다시 초대 (bot + applications.commands 포함):\n     %s\n"
                        "  → 일단 전체(글로벌) 등록으로 진행합니다. 명령어가 보이기까지 최대 1시간 걸릴 수 있습니다.",
                        guild_id, self.invite_url())
        await self.tree.sync()
        log.info("전체(글로벌) 명령어 등록 완료")

    async def on_ready(self):
        log.info("로그인: %s", self.user)
        for g in self.guilds:
            log.info("  참여 중인 서버: %s (ID %s)", g.name, g.id)
        if not self.guilds:
            log.warning("봇이 어떤 서버에도 들어가 있지 않습니다. 초대 링크: %s", self.invite_url())

    async def on_message(self, msg: discord.Message):
        if msg.author.bot or msg.channel.id not in AUTO_CHANNELS:
            return
        att = next((a for a in msg.attachments
                    if (a.content_type or "").startswith("image/") and a.size <= MAX_BYTES), None)
        if not att:
            return
        words = msg.content.split()
        hint = next((maps.resolve(w) for w in words if maps.resolve(w)), None)
        color = next((normalize_color(w) for w in words if normalize_color(w)), None)
        async with msg.channel.typing():
            data = await att.read()
            await _analyze_and_reply(lambda **kw: msg.reply(**kw), data, hint.key if hint else None, color,
                                     owner_id=msg.author.id)


bot = ZoneBot()


async def _check_image(inter: discord.Interaction, att: discord.Attachment) -> bool:
    if not (att.content_type or "").startswith("image/") or att.size > MAX_BYTES:
        await inter.response.send_message("이미지 파일(10MB 이하)을 올려 주세요.", ephemeral=True)
        return False
    return True


@bot.tree.command(name="자기장", description="전체 지도(M) 스크린샷으로 프로 꿀자리 1~3순위를 알려줍니다")
@app_commands.describe(이미지="전체 지도 화면 스크린샷", 내번호="내 팀 번호 (1~4번). 몰라도 버튼으로 고를 수 있음",
                       맵="자동 인식이 틀릴 때만 선택")
@app_commands.choices(맵=MAP_CHOICES, 내번호=NO_CHOICES)
async def zone_cmd(inter: discord.Interaction, 이미지: discord.Attachment,
                   내번호: app_commands.Choice[str] | None = None,
                   맵: app_commands.Choice[str] | None = None):
    if not await _check_image(inter, 이미지):
        return
    await inter.response.defer(thinking=True)
    data = await 이미지.read()
    await _analyze_and_reply(lambda **kw: inter.followup.send(wait=True, **kw), data, 맵.value if 맵 else None,
                             내번호.value if 내번호 else None, owner_id=inter.user.id)


@bot.tree.command(name="거리", description="지도 스크린샷에서 내 위치 ~ 핑, 흰 원까지 거리와 이동 시간을 계산합니다")
@app_commands.describe(이미지="내 아이콘과 핑이 보이는 지도 스크린샷", 내번호="내 팀 번호 (1~4번). 몰라도 버튼으로 고를 수 있음",
                       맵="자동 인식이 틀릴 때만 선택")
@app_commands.choices(맵=MAP_CHOICES, 내번호=NO_CHOICES)
async def dist_cmd(inter: discord.Interaction, 이미지: discord.Attachment,
                   내번호: app_commands.Choice[str] | None = None,
                   맵: app_commands.Choice[str] | None = None):
    if not await _check_image(inter, 이미지):
        return
    await inter.response.defer(thinking=True)
    data = await 이미지.read()
    await _analyze_and_reply(lambda **kw: inter.followup.send(wait=True, **kw), data, 맵.value if 맵 else None,
                             내번호.value if 내번호 else None, want_spots=False, owner_id=inter.user.id)


@bot.tree.command(name="비밀의방", description="내 위치에서 가장 가까운 비밀의 방을 알려줍니다 (이미지 없이 맵만 고르면 전체 위치)")
@app_commands.describe(맵="이미지 없이 쓸 때 필수. 이미지가 있으면 자동 인식",
                       이미지="내 아이콘이 보이는 지도 스크린샷",
                       내번호="내 팀 번호 (1~4번). 몰라도 버튼으로 고를 수 있음")
@app_commands.choices(맵=MAP_CHOICES, 내번호=NO_CHOICES)
async def secret_cmd(inter: discord.Interaction, 맵: app_commands.Choice[str] | None = None,
                     이미지: discord.Attachment | None = None,
                     내번호: app_commands.Choice[str] | None = None):
    if 이미지 is None:
        if 맵 is None:
            await inter.response.send_message("맵을 고르거나 지도 스크린샷을 올려 주세요.", ephemeral=True)
            return
        await inter.response.defer(thinking=True)
        res = await asyncio.get_running_loop().run_in_executor(_worker, secret_overview, 맵.value)
        await inter.followup.send(content=res.text[:1990], files=_file(res))
        return
    if not await _check_image(inter, 이미지):
        return
    await inter.response.defer(thinking=True)
    data = await 이미지.read()
    await _analyze_and_reply(lambda **kw: inter.followup.send(wait=True, **kw), data, 맵.value if 맵 else None,
                             내번호.value if 내번호 else None, want_spots=False, owner_id=inter.user.id,
                             want_secret=True)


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
    lines = [f"- {maps.MAPS[r['map_key']].ko if r['map_key'] in maps.MAPS else '맵 미상'} · "
             f"{r['source']}: {r['matches']:,}경기 / {r['samples']:,}샘플" for r in rows]
    await inter.response.send_message("\n".join(lines))


def run():
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        raise SystemExit("DISCORD_TOKEN 이 없습니다 (.env 확인)")
    bot.run(token, log_handler=None)
