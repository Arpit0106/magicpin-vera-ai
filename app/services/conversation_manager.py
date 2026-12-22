import copy
import threading
from typing import Any, Dict, List, Optional


class ConversationManager:
    """Thread-safe multi-turn conversation state tracker."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conversations: Dict[str, Dict[str, Any]] = {}
        # Track consecutive auto-replies per merchant (survives across new conversation_ids)
        self._merchant_auto_replies: Dict[str, int] = {}

    def get_or_create_conversation(
        self,
        conversation_id: str,
        merchant_id: str,
        customer_id: Optional[str] = None,
        trigger_id: Optional[str] = None,
        suppression_key: Optional[str] = None,
        active_topic: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get existing conversation or initialize a new one thread-safely."""
        with self._lock:
            if conversation_id not in self._conversations:
                self._conversations[conversation_id] = {
                    "conversation_id": conversation_id,
                    "merchant_id": merchant_id,
                    "customer_id": customer_id,
                    "trigger_id": trigger_id,
                    "suppression_key": suppression_key,
                    "active_topic": active_topic or "",
                    "state": "qualifying",  # qualifying | action | confirmed | waiting | ended
                    "history": [],
                    "sent_bodies": [],
                    "last_message_from_bot": "",
                    "last_cta": "",
                    "confirmation_sent": False,
                    "turn_number": 0,
                    "auto_reply_count": 0,
                    "unanswered_count": 0,
                }
            else:
                conv = self._conversations[conversation_id]
                if merchant_id and not conv.get("merchant_id"):
                    conv["merchant_id"] = merchant_id
                if customer_id and not conv.get("customer_id"):
                    conv["customer_id"] = customer_id
                if trigger_id and not conv.get("trigger_id"):
                    conv["trigger_id"] = trigger_id
                if active_topic and not conv.get("active_topic"):
                    conv["active_topic"] = active_topic
            return copy.deepcopy(self._conversations[conversation_id])

    def get_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            return copy.deepcopy(conv) if conv else None

    def add_message(self, conversation_id: str, role: str, message: str, cta: str = "") -> None:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if not conv:
                return
            conv["history"].append({"role": role, "message": message})
            conv["turn_number"] += 1
            if role in ("vera", "merchant_on_behalf"):
                conv["last_message_from_bot"] = message
                if message:
                    conv["sent_bodies"].append(message)
                if cta:
                    conv["last_cta"] = cta
                conv["unanswered_count"] += 1
            else:
                conv["unanswered_count"] = 0

    def update_state(self, conversation_id: str, state: str) -> None:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv:
                conv["state"] = state

    def mark_confirmation_sent(self, conversation_id: str) -> None:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv:
                conv["confirmation_sent"] = True
                conv["state"] = "confirmed"

    def increment_auto_reply(self, merchant_id: str) -> int:
        with self._lock:
            key = merchant_id or "__unknown__"
            self._merchant_auto_replies[key] = self._merchant_auto_replies.get(key, 0) + 1
            return self._merchant_auto_replies[key]

    def reset_auto_reply(self, merchant_id: str) -> None:
        with self._lock:
            key = merchant_id or "__unknown__"
            self._merchant_auto_replies[key] = 0

    def get_sent_bodies(self, conversation_id: str) -> List[str]:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            return list(conv.get("sent_bodies", [])) if conv else []

    def get_history_text(self, conversation_id: str) -> str:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if not conv:
                return ""
            lines = []
            for turn in conv["history"][-10:]:
                role_label = "Vera" if turn["role"] in ("vera", "merchant_on_behalf") else "User"
                lines.append(f"{role_label}: {turn['message']}")
            return "\n".join(lines)

    def clear(self) -> None:
        """Clears ALL conversation and merchant auto-reply state."""
        with self._lock:
            self._conversations.clear()
            self._merchant_auto_replies.clear()


conversation_manager = ConversationManager()
