"""
Session Manager — maintains multi-turn conversation context per user session.
"""

import time
import uuid
from dataclasses import dataclass, field


@dataclass
class Turn:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class Session:
    session_id: str
    turns: list[Turn] = field(default_factory=list)
    last_active: float = field(default_factory=time.time)


class SessionManager:
    def __init__(self, ttl_minutes: int = 30, max_turns: int = 10):
        self._sessions: dict[str, Session] = {}
        self._ttl = ttl_minutes * 60
        self._max_turns = max_turns

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        self._sessions[session_id] = Session(session_id=session_id)
        return session_id

    def get_history(self, session_id: str) -> list[dict]:
        """Returns conversation history as list of {role, content} dicts."""
        self._expire_sessions()
        session = self._sessions.get(session_id)
        if not session:
            return []
        return [{"role": t.role, "content": t.content} for t in session.turns]

    def add_turn(self, session_id: str, question: str, answer: str):
        """Append a user+assistant turn to the session."""
        if session_id not in self._sessions:
            self._sessions[session_id] = Session(session_id=session_id)

        session = self._sessions[session_id]
        session.turns.append(Turn(role="user", content=question))
        session.turns.append(Turn(role="assistant", content=answer))
        session.last_active = time.time()

        # Keep only last max_turns pairs
        if len(session.turns) > self._max_turns * 2:
            session.turns = session.turns[-(self._max_turns * 2):]

    def clear_session(self, session_id: str):
        self._sessions.pop(session_id, None)

    def _expire_sessions(self):
        now = time.time()
        expired = [
            sid for sid, s in self._sessions.items()
            if now - s.last_active > self._ttl
        ]
        for sid in expired:
            del self._sessions[sid]
