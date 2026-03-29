import json
from typing import Dict, List, Optional

from redis import Redis


class HistoryStore:
    """Stores chat history per chat_id in Redis as a JSON list."""
    def __init__(self, redis_url: str, prefix: str = "chat") -> None:
        self.redis = Redis.from_url(redis_url, decode_responses=True)
        self.prefix = prefix

    def _key(self, chat_id: str) -> str:
        return f"{self.prefix}:{chat_id}"

    def append(self, chat_id: Optional[str], role: str, content: str) -> None:
        if not chat_id:
            return
        self.redis.rpush(self._key(chat_id), json.dumps({"role": role, "content": content}))

    def get(self, chat_id: Optional[str], limit: int = 50) -> List[Dict[str, str]]:
        if not chat_id:
            return []
        messages = self.redis.lrange(self._key(chat_id), -limit, -1)
        out = []
        for msg in messages:
            try:
                parsed = json.loads(msg)
                if isinstance(parsed, dict) and "role" in parsed and "content" in parsed:
                    out.append({"role": parsed["role"], "content": parsed["content"]})
            except json.JSONDecodeError:
                continue
        return out

    def delete(self, chat_id: str) -> bool:
        """Remove history for a single chat and return True if key existed."""
        key = self._key(chat_id)
        return bool(self.redis.delete(key))

    def delete_all(self) -> int:
        """Remove history for all chats and return number of deleted keys."""
        chat_ids = self.list_chat_ids()
        if not chat_ids:
            return 0
        deleted = 0
        for cid in chat_ids:
            if self.redis.delete(self._key(cid)):
                deleted += 1
        return deleted

    def list_chat_ids(self) -> List[str]:
        """Return all chat_id values stored in Redis."""
        pattern = f"{self.prefix}:*"
        out = []
        cursor = 0
        while True:
            cursor, keys = self.redis.scan(cursor=cursor, match=pattern, count=100)
            for key in keys:
                if key.startswith(f"{self.prefix}:"):
                    out.append(key[len(self.prefix) + 1 :])
            if cursor == 0:
                break
        return out
