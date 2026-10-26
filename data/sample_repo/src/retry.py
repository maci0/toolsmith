import time

def with_retry(fn, attempts=3, backoff=0.5):
    """Retry decorator-style helper used across the API."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            last = e
            time.sleep(backoff * (2 ** i))
    raise last
