"""In-memory session store with TTL.

Fine for a single replica. For several replicas, implement the same methods on Redis.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from agent_router.llm.base import Message


@dataclass
class Session:
    id: str
    turns: list[Message] = field(default_factory=list)
    last_agent: str | None = None
    updated_at: float = field(default_factory=time.monotonic)


class SessionStore:
    def __init__(
        self,
        *,
        ttl_s: int,
        max_turns: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_s = ttl_s
        self.max_turns = max_turns
        self._clock = clock
        self._sessions: dict[str, Session] = {}
        self._lock = asyncio.Lock()

    async def get_or_create(self, session_id: str | None) -> Session:
        async with self._lock:
            self._evict_expired()
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]
            new_id = session_id or uuid.uuid4().hex
            session = Session(id=new_id, updated_at=self._clock())
            self._sessions[new_id] = session
            return session

    async def append(self, session: Session, user: str, assistant: str, agent: str) -> None:
        async with self._lock:
            session.turns.append(Message(role="user", content=user))
            session.turns.append(Message(role="assistant", content=assistant))
            keep = self.max_turns * 2
            session.turns = session.turns[-keep:] if keep else []
            session.last_agent = agent
            session.updated_at = self._clock()

    async def delete(self, session_id: str) -> bool:
        async with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def __len__(self) -> int:
        return len(self._sessions)

    def _evict_expired(self) -> None:
        now = self._clock()
        expired = [k for k, s in self._sessions.items() if now - s.updated_at > self.ttl_s]
        for key in expired:
            del self._sessions[key]
