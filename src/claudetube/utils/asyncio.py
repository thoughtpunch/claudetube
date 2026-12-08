"""Execute asynchronous provider operations from synchronous callers."""

import asyncio
from concurrent.futures import ThreadPoolExecutor


def run_sync(coro):
    """Run an async coroutine from synchronous code safely.

    Works correctly whether called from:
    - A plain sync context (no event loop running)
    - Inside a running event loop (e.g., MCP server async context)

    Avoids deprecated asyncio.get_event_loop() usage.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No event loop running — safe to use asyncio.run()
        return asyncio.run(coro)
    else:
        # Already inside a running event loop — run in a separate thread
        # to avoid "cannot call run() in a running loop" errors
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
