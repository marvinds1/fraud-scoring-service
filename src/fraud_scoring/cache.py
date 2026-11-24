import threading
import time
from collections import OrderedDict
from collections.abc import Callable


class BoundedCache[K, V]:
    """Thread-safe LRU map with an optional TTL, so memory stays bounded whatever the traffic.

    With ``refresh_on_access`` the TTL measures idle time (sliding expiry); otherwise it
    measures time since the entry was written.
    """

    def __init__(
        self,
        max_entries: int,
        ttl_seconds: float | None = None,
        refresh_on_access: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._max = max_entries
        self._ttl = ttl_seconds
        self._refresh = refresh_on_access
        self._clock = clock
        self._data: OrderedDict[K, tuple[float, V]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: K) -> V | None:
        with self._lock:
            return self._get(key)

    def get_or_create(self, key: K, factory: Callable[[], V]) -> V:
        with self._lock:
            value = self._get(key)
            if value is None:
                value = factory()
                self._put(key, value)
            return value

    def put_if_absent(self, key: K, value: V) -> V:
        """Stores ``value`` unless a live entry exists; returns whichever value is stored."""
        with self._lock:
            existing = self._get(key)
            if existing is not None:
                return existing
            self._put(key, value)
            return value

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def _get(self, key: K) -> V | None:
        item = self._data.get(key)
        if item is None:
            return None
        written, value = item
        now = self._clock()
        if self._ttl is not None and now - written > self._ttl:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        if self._refresh:
            self._data[key] = (now, value)
        return value

    def _put(self, key: K, value: V) -> None:
        self._data[key] = (self._clock(), value)
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)
