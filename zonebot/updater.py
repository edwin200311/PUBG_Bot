"""시작할 때 GitHub 저장소에서 최신 코드를 받아 덮어쓴다 (DisHost 처럼 파일을 하나씩 올려야 하는 호스팅용).

- 받는 것: 저장소의 모든 파일 (zonebot/, assets/, main.py, requirements.txt ...)
- 절대 건드리지 않는 것: data/ (수집 DB), .env, *.db, *.sqlite
- 바뀐 파일이 있으면 봇을 새 코드로 한 번 다시 시작한다. requirements.txt 가 바뀌면 pip install 도 한다.

환경 변수
  ZB_UPDATE_REPO   예: edwin200311/PUBG_Bot   (비우면 업데이트 안 함)
  ZB_UPDATE_BRANCH 기본 main
  ZB_UPDATE_TOKEN  비공개 저장소일 때만 (GitHub 토큰, 읽기 권한)
"""
from __future__ import annotations

import io
import logging
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

log = logging.getLogger("zonebot.updater")
ROOT = Path(__file__).resolve().parent.parent
PROTECT_DIRS = ("data/", ".git/")
PROTECT_FILES = (".env",)
PROTECT_EXT = (".db", ".sqlite", ".sqlite3", ".db-journal", ".db-wal")


def _protected(rel: str) -> bool:
    return (rel.startswith(PROTECT_DIRS) or rel in PROTECT_FILES or rel.endswith(PROTECT_EXT)
            or "__pycache__/" in rel)


def download(repo: str, branch: str = "main", token: str | None = None) -> bytes:
    url = f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}"
    req = urllib.request.Request(url, headers={"User-Agent": "zonebot-updater"})
    if token:
        req = urllib.request.Request(f"https://api.github.com/repos/{repo}/zipball/{branch}",
                                     headers={"User-Agent": "zonebot-updater",
                                              "Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def apply_zip(data: bytes, root: Path = ROOT) -> list[str]:
    """zip 내용을 root 에 덮어쓴다 (내용이 같은 파일은 건너뜀). 바뀐 파일 경로 목록을 돌려준다."""
    changed = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        top = os.path.commonprefix(names).split("/")[0] + "/" if names else ""
        for n in names:
            rel = n[len(top):] if n.startswith(top) else n
            if not rel or _protected(rel) or ".." in Path(rel).parts:
                continue
            new = z.read(n)
            dst = root / rel
            if dst.exists() and dst.read_bytes() == new:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            tmp.write_bytes(new)
            os.replace(tmp, dst)
            changed.append(rel)
    return changed


def update_and_restart() -> None:
    """main.py 맨 앞에서 호출. 실패해도 지금 있는 코드로 그냥 실행한다."""
    repo = os.environ.get("ZB_UPDATE_REPO", "").strip()
    if not repo or os.environ.get("ZB_UPDATED") == "1":
        return
    try:
        data = download(repo, os.environ.get("ZB_UPDATE_BRANCH", "main"), os.environ.get("ZB_UPDATE_TOKEN"))
        changed = apply_zip(data)
    except Exception as e:  # 네트워크 오류 등
        log.warning("자동 업데이트 실패 (지금 코드로 실행): %s", e)
        return
    if not changed:
        log.info("자동 업데이트: 최신 상태")
        return
    log.info("자동 업데이트: %d개 파일 바뀜 → %s", len(changed), ", ".join(changed[:15]))
    if "requirements.txt" in changed:
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")])
    os.environ["ZB_UPDATED"] = "1"          # 다시 시작한 뒤에는 또 받지 않음
    os.execv(sys.executable, [sys.executable] + sys.argv)
