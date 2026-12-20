"""Release unused glibc heap pages at worker lifecycle boundaries."""
import ctypes
import gc
import os
from pathlib import Path


def _rss_bytes():
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def release_unused_host_memory():
    """Keep live tensors/state intact; return only allocator-owned free pages."""
    if os.environ.get("OPSD_HOST_MEMORY_TRIM", "0") != "1":
        return None
    before = _rss_bytes()
    collected = gc.collect()
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except (OSError, AttributeError):
        return {"supported": False, "collected": collected}
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    result = trim(0)
    return {"supported": True, "malloc_trim_result": result,
            "collected": collected, "rss_before_bytes": before,
            "rss_after_bytes": _rss_bytes()}
