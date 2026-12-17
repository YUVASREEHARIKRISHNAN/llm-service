from app.cache import TTLCache, make_key


def test_set_get_and_stats():
    c = TTLCache(60, 10)
    assert c.get("a") is None
    c.set("a", 1)
    assert c.get("a") == 1 and c.stats() == {"items": 1, "hits": 1, "misses": 1}


def test_entries_expire():
    c = TTLCache(0, 10)
    c.set("a", 1)
    assert c.get("a") is None


def test_oldest_entry_is_evicted():
    c = TTLCache(60, 2)
    c.set("a", 1); c.set("b", 2); c.get("a"); c.set("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3


def test_key_ignores_case_and_spacing():
    assert make_key("chat", "Hello   World") == make_key("chat", "hello world")
    assert make_key("chat", "a") != make_key("extract", "a")
