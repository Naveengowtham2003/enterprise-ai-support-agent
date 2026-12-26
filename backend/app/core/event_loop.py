import asyncio
import sys


def create_selector_event_loop(
    use_subprocess: bool = False,
) -> asyncio.AbstractEventLoop:
    """
    Create an event loop compatible with asynchronous Psycopg
    connections on Windows.
    """

    if sys.platform == "win32":
        return asyncio.SelectorEventLoop()

    return asyncio.new_event_loop()