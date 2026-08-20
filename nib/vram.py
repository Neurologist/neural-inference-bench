"""NVML-based VRAM high-water-mark sampling.

We sample at 50 ms because allocation spikes during prefill are short-lived
and the high-water mark — not the mean — is what OOMs your pod.
"""

from __future__ import annotations

import threading
import time


class VramMonitor:
    """Background sampler for a single CUDA device's memory usage."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.05):
        self.device_index = device_index
        self.interval_s = interval_s
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle = None

    def __enter__(self) -> "VramMonitor":
        try:
            import pynvml
        except ImportError:
            return self  # degrade gracefully: peak stays 0, reported as n/a
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        self._pynvml = pynvml
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._handle is not None:
            self._pynvml.nvmlShutdown()

    def _loop(self) -> None:
        while not self._stop.is_set():
            info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            if info.used > self.peak_bytes:
                self.peak_bytes = info.used
            time.sleep(self.interval_s)

    @property
    def peak_gb(self) -> float | None:
        return self.peak_bytes / 2**30 if self.peak_bytes else None
