"""Tiny request micro-batcher for concurrent encoder inference.

Multiple streaming sessions call the model from separate worker threads. This
collects same-key requests that arrive within a short window and hands them to
one batched forward call. Grouping is by key (model id + exact input length),
so items inside a batch always have identical shapes; ordering of results
matches the submitted payloads.
"""

from __future__ import annotations

import queue
import threading
import time


class _Request:
    __slots__ = ("error", "event", "key", "payload", "result")

    def __init__(self, key, payload) -> None:
        self.key = key
        self.payload = payload
        self.event = threading.Event()
        self.result = None
        self.error: BaseException | None = None


class MicroBatcher:
    """Collect requests for ``wait_ms`` and run one batch per key."""

    def __init__(self, batch_fn, *, max_batch_size: int = 8,
                 wait_ms: float = 2.0, name: str = "onebit-batcher") -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self.batch_fn = batch_fn
        self.max_batch_size = int(max_batch_size)
        self.wait_s = max(0.0, float(wait_ms) / 1000.0)
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._name = name

    def _ensure_started(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run, name=self._name, daemon=True
                )
                self._thread.start()

    def submit(self, key, payload):
        self._ensure_started()
        request = _Request(key, payload)
        self._queue.put(request)
        request.event.wait()
        if request.error is not None:
            raise request.error
        return request.result

    def _run(self) -> None:
        while True:
            first = self._queue.get()
            pending = [first]
            deadline = time.perf_counter() + self.wait_s
            while len(pending) < self.max_batch_size:
                timeout = deadline - time.perf_counter()
                if timeout <= 0:
                    break
                try:
                    pending.append(self._queue.get(timeout=timeout))
                except queue.Empty:
                    break
            groups: dict = {}
            for request in pending:
                groups.setdefault(request.key, []).append(request)
            for key, requests in groups.items():
                try:
                    results = self.batch_fn(key, [r.payload for r in requests])
                    if len(results) != len(requests):
                        raise RuntimeError(
                            f"batch_fn returned {len(results)} results for {len(requests)} requests"
                        )
                except BaseException as exc:  # noqa: BLE001 - propagate to waiters
                    for request in requests:
                        request.error = exc
                        request.event.set()
                    continue
                for request, result in zip(requests, results):
                    request.result = result
                    request.event.set()

    def stats(self) -> dict:
        return {
            "max_batch_size": self.max_batch_size,
            "wait_ms": self.wait_s * 1000.0,
            "alive": bool(self._thread and self._thread.is_alive()),
        }
