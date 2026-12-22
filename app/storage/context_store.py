import copy
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

VALID_SCOPES = frozenset({"category", "merchant", "customer", "trigger"})


class ContextStore:
    """Thread-safe, versioned in-memory context store.

    Contract (per challenge-testing-brief.md §2.1):
    - Identity key is (scope, context_id).
    - Reposting the exact same version is an idempotent no-op (does not overwrite).
    - A strictly higher version atomically replaces the prior version.
    - A strictly lower version is rejected as stale_version (409).
    - Deep copies prevent callers from accidentally mutating stored state.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # (scope, context_id) -> {"version": int, "payload": dict, "stored_at": str}
        self._store: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def push(
        self,
        scope: str,
        context_id: str,
        version: int,
        payload: Dict[str, Any],
    ) -> Tuple[bool, int, str]:
        """Thread-safe context ingestion.

        Returns:
            (accepted, current_stored_version, status)
            status is one of: "stored", "updated", "idempotent_noop", "stale_version"
        """
        key = (scope, context_id)
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        payload_copy = copy.deepcopy(payload)

        with self._lock:
            existing = self._store.get(key)
            if existing is not None:
                cur_ver = existing["version"]
                if cur_ver > version:
                    return False, cur_ver, "stale_version"
                if cur_ver == version:
                    # True idempotent no-op: do not overwrite prior payload.
                    return True, cur_ver, "idempotent_noop"
                self._store[key] = {
                    "version": version,
                    "payload": payload_copy,
                    "stored_at": now_iso,
                }
                return True, version, "updated"

            self._store[key] = {
                "version": version,
                "payload": payload_copy,
                "stored_at": now_iso,
            }
            return True, version, "stored"

    def get(self, scope: str, context_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a deep copy of the payload for a specific context object."""
        key = (scope, context_id)
        with self._lock:
            entry = self._store.get(key)
            return copy.deepcopy(entry["payload"]) if entry else None

    def get_version(self, scope: str, context_id: str) -> Optional[int]:
        """Retrieve the current version of a specific context object."""
        key = (scope, context_id)
        with self._lock:
            entry = self._store.get(key)
            return entry["version"] if entry else None

    def get_entry(self, scope: str, context_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve version, stored_at, and payload copy."""
        key = (scope, context_id)
        with self._lock:
            entry = self._store.get(key)
            return copy.deepcopy(entry) if entry else None

    def get_all(self, scope: str) -> List[Dict[str, Any]]:
        """Retrieve deep copies of all payloads under a specific scope."""
        with self._lock:
            return [
                copy.deepcopy(value["payload"])
                for (s, _), value in self._store.items()
                if s == scope
            ]

    def get_all_ids(self, scope: str) -> List[str]:
        """Retrieve sorted context_ids under a specific scope."""
        with self._lock:
            return sorted(cid for (s, cid) in self._store.keys() if s == scope)

    def get_customers_for_merchant(self, merchant_id: str) -> List[Dict[str, Any]]:
        """Return all stored customer payloads belonging to merchant_id."""
        with self._lock:
            return [
                copy.deepcopy(value["payload"])
                for (s, _), value in self._store.items()
                if s == "customer" and value["payload"].get("merchant_id") == merchant_id
            ]

    def get_counts(self) -> Dict[str, int]:
        """Returns the number of loaded contexts per scope."""
        counts: Dict[str, int] = {
            "category": 0,
            "merchant": 0,
            "customer": 0,
            "trigger": 0,
        }
        with self._lock:
            for (scope, _) in self._store.keys():
                counts[scope] = counts.get(scope, 0) + 1
        return counts

    def clear(self) -> None:
        """Wipes the entire store (for teardown/testing)."""
        with self._lock:
            self._store.clear()


# Singleton instance of the context store
store = ContextStore()
