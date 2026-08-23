"""
Retry-with-backoff for OpenAI/RAGAS API calls. Observed failure mode: a
transient SSL handshake timeout crashed the very first embedding call of the
pilot run outright. ~800 generations plus RAGAS calls in the full run would
lose hours of work to any single flaky request without this.
"""

from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")


def with_retry(fn: Callable[[], T], max_retries: int = 4, base_delay: float = 2.0, label: str = "") -> T:
    """Calls fn() with exponential backoff (base_delay * 2**attempt).
    Re-raises the last exception if all attempts fail -- callers (the batch
    run scripts) decide whether to skip the item and continue or abort."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 -- deliberately broad: network/API errors vary by library
            last_exc = e
            if attempt < max_retries - 1:
                delay = base_delay * (2**attempt)
                print(
                    f"  WARNING: {label or 'API call'} failed ({e!r}), "
                    f"retrying in {delay:.0f}s (attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc
