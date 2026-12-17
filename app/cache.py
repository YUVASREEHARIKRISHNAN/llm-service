import hashlib
import json
import re
import time
from collections import OrderedDict


class TTLCache:
    """Small in-memory cache: entries expire after `ttl` seconds, oldest are dropped first."""

    def __init__(self, ttl, max_items):
        self.ttl, self.max = ttl, max_items
        self.d, self.hits, self.misses = OrderedDict(), 0, 0

    def get(self, key):
        item = self.d.get(key)
        if item and item[0] > time.time():
            self.d.move_to_end(key)
            self.hits += 1
            return item[1]
        self.d.pop(key, None)
        self.misses += 1
        return None

    def set(self, key, value):
        self.d[key] = (time.time() + self.ttl, value)
        self.d.move_to_end(key)
        while len(self.d) > self.max:
            self.d.popitem(last=False)

    def stats(self):
        return {"items": len(self.d), "hits": self.hits, "misses": self.misses}


def make_key(*parts):
    raw = json.dumps(parts, sort_keys=True, ensure_ascii=False).lower()
    return hashlib.sha256(re.sub(r"\s+", " ", raw).encode()).hexdigest()
