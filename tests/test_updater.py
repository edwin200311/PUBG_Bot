"""자동 업데이트: data/ 와 .env 는 지키고 나머지만 덮어쓴다."""
import io
import zipfile

from zonebot.updater import apply_zip


def _zip(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, c in files.items():
            z.writestr("PUBG_Bot-main/" + n, c)
    return b.getvalue()


def test_apply_zip_protects_data(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "zonebot.db").write_bytes(b"MY DB")
    (tmp_path / ".env").write_text("DISCORD_TOKEN=secret")
    (tmp_path / "zonebot").mkdir()
    (tmp_path / "zonebot" / "a.py").write_text("old")
    (tmp_path / "same.txt").write_text("same")
    z = _zip({"zonebot/a.py": "new", "zonebot/b.py": "added", "same.txt": "same",
              "data/zonebot.db": "EMPTY", ".env": "DISCORD_TOKEN=", "x.db": "no", "../evil": "no"})
    changed = apply_zip(z, tmp_path)
    assert sorted(changed) == ["zonebot/a.py", "zonebot/b.py"]
    assert (tmp_path / "zonebot" / "a.py").read_text() == "new"
    assert (tmp_path / "data" / "zonebot.db").read_bytes() == b"MY DB"
    assert (tmp_path / ".env").read_text() == "DISCORD_TOKEN=secret"
    assert not (tmp_path / "x.db").exists() and not (tmp_path.parent / "evil").exists()
    assert apply_zip(z, tmp_path) == []          # 두 번째는 바뀐 것 없음
