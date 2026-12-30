"""In-memory conversation memory so users can ask follow-up questions.

Only the last N turns are kept per session (context management: older turns rarely matter for
resolving "what about contractors?" and would cost tokens on every request).
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str


class ConversationStore:
    def __init__(self, max_turns: int = 6, max_sessions: int = 1000):
        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, deque[Turn]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex

    def history(self, session_id: str) -> list[Turn]:
        with self._lock:
            turns = self._sessions.get(session_id)
            if turns is None:
                return []
            self._sessions.move_to_end(session_id)
            return list(turns)

    def append(self, session_id: str, turn: Turn) -> None:
        if self.max_turns == 0:
            return
        with self._lock:
            turns = self._sessions.get(session_id)
            if turns is None:
                turns = deque(maxlen=self.max_turns)
                self._sessions[session_id] = turns
            turns.append(turn)
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_sessions:  # evict least-recently-used sessions
                self._sessions.popitem(last=False)

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
