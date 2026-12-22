import threading
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Set, Tuple


def parse_iso_utc(ts: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp into a timezone-aware UTC datetime."""
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


class SuppressionManager:
    """Thread-safe suppression, opt-out, backoff, and anti-repetition manager."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._suppressed_keys: Set[str] = set()
        self._dispatched_triggers: Set[Tuple[str, str]] = set()
        self._merchant_opt_outs: Dict[str, Optional[datetime]] = {}
        self._merchant_wait_until: Dict[str, datetime] = {}
        self._ended_conversations: Set[str] = set()
        self._recent_merchant_touches: Dict[str, List[datetime]] = {}
        self._used_conversation_ids: Set[str] = set()

    def is_suppressed(self, key: str) -> bool:
        if not key:
            return False
        with self._lock:
            return key in self._suppressed_keys

    def suppress(self, key: str) -> None:
        if not key:
            return
        with self._lock:
            self._suppressed_keys.add(key)

    def mark_trigger_dispatched(self, merchant_id: str, trigger_id: str) -> None:
        if not merchant_id or not trigger_id:
            return
        with self._lock:
            self._dispatched_triggers.add((merchant_id, trigger_id))

    def is_trigger_dispatched(self, merchant_id: str, trigger_id: str) -> bool:
        with self._lock:
            return (merchant_id, trigger_id) in self._dispatched_triggers

    def opt_out_merchant(
        self,
        merchant_id: str,
        now: Optional[datetime] = None,
        days: int = 30,
    ) -> None:
        """Suppress proactive outreach to a merchant after hostility/opt-out."""
        if not merchant_id:
            return
        ref = now or datetime.now(timezone.utc)
        until = ref + timedelta(days=days) if days > 0 else None
        with self._lock:
            self._merchant_opt_outs[merchant_id] = until

    def is_merchant_opted_out(
        self,
        merchant_id: str,
        now: Optional[datetime] = None,
    ) -> bool:
        if not merchant_id:
            return False
        ref = now or datetime.now(timezone.utc)
        with self._lock:
            if merchant_id not in self._merchant_opt_outs:
                return False
            until = self._merchant_opt_outs[merchant_id]
            if until is None:
                return True
            if ref < until:
                return True
            # Opt-out window elapsed
            del self._merchant_opt_outs[merchant_id]
            return False

    def set_merchant_wait(
        self,
        merchant_id: str,
        wait_seconds: int,
        now: Optional[datetime] = None,
    ) -> None:
        if not merchant_id or wait_seconds <= 0:
            return
        ref = now or datetime.now(timezone.utc)
        with self._lock:
            self._merchant_wait_until[merchant_id] = ref + timedelta(seconds=wait_seconds)

    def is_merchant_waiting(
        self,
        merchant_id: str,
        now: Optional[datetime] = None,
    ) -> bool:
        if not merchant_id:
            return False
        ref = now or datetime.now(timezone.utc)
        with self._lock:
            until = self._merchant_wait_until.get(merchant_id)
            if not until:
                return False
            if ref < until:
                return True
            del self._merchant_wait_until[merchant_id]
            return False

    def clear_merchant_wait(self, merchant_id: str) -> None:
        with self._lock:
            self._merchant_wait_until.pop(merchant_id, None)

    def end_conversation(self, conversation_id: str) -> None:
        if conversation_id:
            with self._lock:
                self._ended_conversations.add(conversation_id)

    def is_conversation_ended(self, conversation_id: str) -> bool:
        with self._lock:
            return conversation_id in self._ended_conversations

    def register_conversation_id(self, conversation_id: str) -> None:
        if conversation_id:
            with self._lock:
                self._used_conversation_ids.add(conversation_id)

    def is_conversation_id_used(self, conversation_id: str) -> bool:
        with self._lock:
            return conversation_id in self._used_conversation_ids

    def record_merchant_touch(self, merchant_id: str, at: Optional[datetime] = None) -> None:
        if not merchant_id:
            return
        ref = at or datetime.now(timezone.utc)
        with self._lock:
            self._recent_merchant_touches.setdefault(merchant_id, []).append(ref)

    def get_recent_touch_count(
        self,
        merchant_id: str,
        now: Optional[datetime] = None,
        window_hours: int = 24,
    ) -> int:
        ref = now or datetime.now(timezone.utc)
        cutoff = ref - timedelta(hours=window_hours)
        with self._lock:
            touches = self._recent_merchant_touches.get(merchant_id, [])
            active = [t for t in touches if t >= cutoff]
            self._recent_merchant_touches[merchant_id] = active
            return len(active)

    def clear(self) -> None:
        """Resets all suppression, opt-out, wait, and conversation-end state."""
        with self._lock:
            self._suppressed_keys.clear()
            self._dispatched_triggers.clear()
            self._merchant_opt_outs.clear()
            self._merchant_wait_until.clear()
            self._ended_conversations.clear()
            self._recent_merchant_touches.clear()
            self._used_conversation_ids.clear()


# Singleton instance of the suppression manager
suppression_manager = SuppressionManager()
