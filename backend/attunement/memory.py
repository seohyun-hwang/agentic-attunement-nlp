"""Short per-session conversation memory, kept in process."""
from __future__ import annotations

import time
from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    user: str
    assistant: str
    emotion: str = ""  # one-line summary of the expression read on that turn


class SessionMemory:
    def __init__(self, max_turns: int = 6, ttl_seconds: float = 3600, max_sessions: int = 500):
        self.max_turns = max_turns
        self.ttl = ttl_seconds
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, tuple[float, deque[Turn]]] = OrderedDict()

    def _prune(self, now: float) -> None:
        expired = [key for key, (seen, _) in self._sessions.items() if now - seen > self.ttl]
        for key in expired:
            del self._sessions[key]
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def history(self, session_id: str) -> list[Turn]:
        if not session_id or self.max_turns <= 0:
            return []
        self._prune(time.monotonic())
        entry = self._sessions.get(session_id)
        return list(entry[1]) if entry else []

    def remember(self, session_id: str, turn: Turn) -> None:
        if not session_id or self.max_turns <= 0:
            return
        now = time.monotonic()
        _, turns = self._sessions.pop(session_id, (now, deque(maxlen=self.max_turns)))
        turns.append(turn)
        self._sessions[session_id] = (now, turns)
        self._prune(now)

    def forget(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
