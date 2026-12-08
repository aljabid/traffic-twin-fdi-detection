from __future__ import annotations

import math
import sqlite3
import time
from pathlib import Path
from threading import RLock


class ReplayError(ValueError):
    pass


class ReplayGuard:
    def __init__(self, tolerance_seconds: float = 30, *, state_path: str | Path | None = None):
        self.tolerance_seconds = tolerance_seconds
        self._nonces: dict[tuple[str, bytes], float] = {}
        self._sequences: dict[tuple[str, str], tuple[int, float]] = {}
        self._next_prune = -math.inf
        self._lock = RLock()
        self._db: sqlite3.Connection | None = None
        if state_path is not None:
            path = Path(state_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS replay_state (
                    device_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    sequence_number INTEGER NOT NULL,
                    expires_at REAL NOT NULL,
                    PRIMARY KEY (device_id, session_id)
                )
                """
            )
            for device_id, session_id, sequence_number, expires_at in self._db.execute(
                "SELECT device_id, session_id, sequence_number, expires_at FROM replay_state"
            ):
                self._sequences[(device_id, session_id)] = (sequence_number, expires_at)

    def validate(
        self,
        device_id: str,
        session_id: str,
        nonce: bytes,
        sequence_number: int,
        timestamp: float,
        now: float | None = None,
    ) -> None:
        now = time.time() if now is None else now
        if not math.isfinite(timestamp) or abs(now - timestamp) > self.tolerance_seconds:
            raise ReplayError("Message timestamp outside permitted window")
        with self._lock:
            self._prune(now)
            nonce_key = (session_id, nonce)
            if nonce_key in self._nonces:
                raise ReplayError("Duplicate nonce")
            sequence_key = (device_id, session_id)
            previous, previous_expiry = self._sequences.get(sequence_key, (-1, -math.inf))
            if sequence_number <= previous:
                raise ReplayError("Non-increasing sequence number")
            expires_at = max(previous_expiry, timestamp + self.tolerance_seconds)
            if self._db is not None:
                self._db.execute(
                    "INSERT OR REPLACE INTO replay_state VALUES (?, ?, ?, ?)",
                    (device_id, session_id, sequence_number, expires_at),
                )
            self._nonces[nonce_key] = expires_at
            self._sequences[sequence_key] = (sequence_number, expires_at)

    def _prune(self, now: float) -> None:
        if now < self._next_prune:
            return
        self._next_prune = now + self.tolerance_seconds
        self._nonces = {key: expiry for key, expiry in self._nonces.items() if expiry >= now}
        self._sequences = {key: item for key, item in self._sequences.items() if item[1] >= now}
        if self._db is not None:
            self._db.execute("DELETE FROM replay_state WHERE expires_at < ?", (now,))

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None
