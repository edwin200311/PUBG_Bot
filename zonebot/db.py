"""SQLite 저장소."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from .maps import TELEMETRY_TO_KEY

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,          -- tournament / ranked / manual
    label TEXT,                    -- 대회 이름 등
    map_key TEXT,
    game_mode TEXT,
    match_type TEXT,
    created_at TEXT,
    n_samples INTEGER DEFAULT 0,
    imported_at REAL
);
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    map_key TEXT NOT NULL,
    phase INTEGER NOT NULL,
    wx REAL, wy REAL, wr REAL,
    bx REAL, by REAL, br REAL,
    team_id INTEGER,
    x REAL, y REAL, spread REAL,
    n_alive INTEGER,
    rank INTEGER,
    survived_next INTEGER,
    alive_teams INTEGER
);
CREATE INDEX IF NOT EXISTS idx_samples_map_phase ON samples(map_key, phase);
CREATE INDEX IF NOT EXISTS idx_samples_map_wr ON samples(map_key, wr);
CREATE TABLE IF NOT EXISTS skipped_matches (   -- 랭크 맵 아님 / 경쟁전 아님 등 → 다시 받지 않음
    id TEXT PRIMARY KEY,
    reason TEXT,
    at REAL
);
CREATE TABLE IF NOT EXISTS spot_names (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    map_key TEXT NOT NULL,
    x REAL NOT NULL, y REAL NOT NULL,
    radius REAL NOT NULL DEFAULT 6000,   -- cm
    name TEXT NOT NULL,
    note TEXT
);
"""


class Store:
    def __init__(self, path: str | Path = "data/zonebot.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # 읽기는 다른 스레드에서 해도 안전하게 (봇은 작업 스레드에서 DB 를 읽음)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def has_match(self, match_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM matches WHERE id=?", (match_id,)).fetchone() is not None

    def is_skipped(self, match_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM skipped_matches WHERE id=?", (match_id,)).fetchone() is not None

    def mark_skipped(self, match_id: str, reason: str):
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO skipped_matches VALUES (?,?,?)",
                              (match_id, reason, time.time()))

    def add_match(self, summary: dict, source: str, samples: list, label: str | None = None):
        with self.conn:
            self.conn.execute("DELETE FROM matches WHERE id=?", (summary["id"],))
            self.conn.execute(
                "INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?)",
                (summary["id"], source, label,
                 samples[0].map_key if samples else TELEMETRY_TO_KEY.get(summary.get("map_name") or ""),
                 summary.get("game_mode"), summary.get("match_type"), summary.get("created_at"),
                 len(samples), time.time()))
            self.conn.executemany(
                """INSERT INTO samples (match_id,map_key,phase,wx,wy,wr,bx,by,br,team_id,x,y,spread,
                   n_alive,rank,survived_next,alive_teams)
                   VALUES (:match_id,:map_key,:phase,:wx,:wy,:wr,:bx,:by,:br,:team_id,:x,:y,:spread,
                   :n_alive,:rank,:survived_next,:alive_teams)""",
                [s.as_row() for s in samples])

    def samples(self, map_key: str, phase: int | None = None) -> list[sqlite3.Row]:
        q = ("SELECT s.*, m.source, m.created_at FROM samples s JOIN matches m ON m.id = s.match_id "
             "WHERE s.map_key=?")
        args: list = [map_key]
        if phase is not None:
            q += " AND s.phase BETWEEN ? AND ?"
            args += [phase - 1, phase + 1]
        return self.conn.execute(q, args).fetchall()

    def near_samples(self, map_key: str, wx: float, wy: float, wr: float):
        """추천에 쓸 만한 표본만 (흰 원 크기·위치가 비슷하고, 자리가 이번 흰 원 안). → numpy 배열 + match_id
        열: wx, wy, wr, x, y, rank, survived_next, source, spread, match_id"""
        rows = self.conn.execute(
            "SELECT s.wx, s.wy, s.wr, s.x, s.y, COALESCE(s.rank, 0), COALESCE(s.survived_next, 0), "
            "m.source, COALESCE(s.spread, 0), s.match_id "
            "FROM samples s JOIN matches m ON m.id = s.match_id "
            "WHERE s.map_key = ? AND s.wr BETWEEN ? AND ? "
            "AND s.wx BETWEEN ? AND ? AND s.wy BETWEEN ? AND ? "
            "AND s.x BETWEEN ? AND ? AND s.y BETWEEN ? AND ?",
            (map_key, wr * 0.6, wr * 1.65, wx - wr * 0.8, wx + wr * 0.8, wy - wr * 0.8, wy + wr * 0.8,
             wx - wr * 1.03, wx + wr * 1.03, wy - wr * 1.03, wy + wr * 1.03)).fetchall()
        return rows

    def has_samples(self, map_key: str) -> bool:
        return self.conn.execute("SELECT 1 FROM samples WHERE map_key=? LIMIT 1", (map_key,)).fetchone() is not None

    def phase_radii(self, map_key: str) -> dict[int, float]:
        rows = self.conn.execute(
            "SELECT phase, AVG(wr) r FROM samples WHERE map_key=? GROUP BY phase", (map_key,)).fetchall()
        return {r["phase"]: r["r"] for r in rows}

    def spot_names(self, map_key: str) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM spot_names WHERE map_key=?", (map_key,)).fetchall()

    def add_spot_name(self, map_key: str, x: float, y: float, name: str, radius: float = 6000, note=None):
        with self.conn:
            self.conn.execute("INSERT INTO spot_names (map_key,x,y,radius,name,note) VALUES (?,?,?,?,?,?)",
                              (map_key, x, y, radius, name, note))

    def stats(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT COALESCE(map_key, '?') map_key, source, COUNT(*) matches, "
            "COALESCE(SUM(n_samples), 0) samples, SUM(n_samples = 0) empty "
            "FROM matches GROUP BY 1, source ORDER BY 1").fetchall()

    def delete_empty_matches(self) -> int:
        """샘플이 0개인 경기 기록 삭제 → 다음 수집 때 다시 받음."""
        with self.conn:
            return self.conn.execute("DELETE FROM matches WHERE n_samples = 0").rowcount
