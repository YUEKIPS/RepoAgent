"""Task-scoped connection pool; no request retry or model conversation state."""

import asyncio
import socket
import sys

from repoagent.models.base import ModelServiceError


def require_windows_loopback():
    """Fail promptly in environments that block asyncio's Windows self-connection."""
    if sys.platform != "win32":
        return
    try:
        with (
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener,
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connector,
        ):
            listener.settimeout(1)
            connector.settimeout(1)
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            connector.connect(listener.getsockname())
            accepted, _ = listener.accept()
            accepted.close()
    except OSError:
        raise ModelServiceError(
            "Windows local loopback is unavailable. Run this command in a process that permits local connections.",
            code="local_loopback_unavailable",
        ) from None


class RequestTransport:
    def __init__(self, factory, timeout):
        self.runner = asyncio.Runner()
        self.client = factory(timeout)
        self.entered = self.closed = False

    def run(self, coroutine):
        if self.closed:
            coroutine.close()
            raise RuntimeError("Transport closed")
        if not self.entered:
            self.runner.run(self.client.__aenter__())
            self.entered = True
        return self.runner.run(coroutine)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.entered:
                self.runner.run(self.client.__aexit__(None, None, None))
        finally:
            self.runner.close()
