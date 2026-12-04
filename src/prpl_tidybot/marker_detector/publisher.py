"""Generic multiprocessing-connection publisher.

A `Publisher` runs a worker thread that repeatedly calls `get_data()` and
stamps a timestamp, plus a per-connection thread that blocks until the client
sends a sentinel and replies with the most recent payload. Subclasses override
`get_data` (e.g. `MarkerDetectorServer`, `CameraServer`).

Each connection authenticates in its own thread, so one that fails or never
answers (a port probe, a wrong key) is dropped without stopping the server or
delaying other clients.

Adapted from `yixuanhuang98/tidybot_server/server/publisher.py`.
"""

import time
from multiprocessing import AuthenticationError
from multiprocessing.connection import (
    Connection,
    Listener,
    answer_challenge,
    deliver_challenge,
)
from threading import Thread
from typing import Any, Optional

from prpl_tidybot.third_party.constants import CONN_AUTHKEY


class Publisher:
    """Threaded publisher that ships the latest `get_data()` result over a socket."""

    def __init__(self, hostname: str = "localhost", port: int = 6000) -> None:
        # No authkey here: `accept` would then authenticate in the accept loop.
        self.listener = Listener((hostname, port))
        self.data: Optional[Any] = None
        self.timestamp: Optional[float] = None

    def get_data(self) -> Any:
        """Produce the next payload.

        Subclasses override; base impl is a heartbeat.
        """
        time.sleep(0.033)
        return {"timestamp": time.time()}

    def worker(self) -> None:
        """Continuously refresh `self.data` from `get_data()`."""
        while True:
            data = self.get_data()
            self.data = data
            self.timestamp = time.time()

    def clean_up(self) -> None:
        """Subclass hook for tearing down resources on shutdown."""
        print("Cleaning up")

    def handle_conn(self, conn: Connection) -> None:
        """Per-client loop: wait for fresh data, then reply on each recv()."""
        last_timestamp = self.timestamp
        try:
            while True:
                while self.timestamp == last_timestamp:
                    time.sleep(0.0001)
                last_timestamp = self.timestamp

                conn.recv()
                conn.send(self.data)
        except (ConnectionResetError, EOFError, BrokenPipeError):
            pass

    def authenticate_and_handle(self, conn: Connection) -> None:
        """Serve `conn` only if it proves it has the key; otherwise close it."""
        try:
            # The same exchange, in the same order, as `Listener.accept` with a key.
            deliver_challenge(conn, CONN_AUTHKEY)
            answer_challenge(conn, CONN_AUTHKEY)
        except (
            AuthenticationError,
            EOFError,
            OSError,
            AssertionError,
            ValueError,
        ) as e:
            print(f"Rejected a connection: {type(e).__name__}")
            conn.close()
            return
        self.handle_conn(conn)

    def run(self) -> None:
        """Bind the listener and serve forever, one thread per connection."""
        try:
            Thread(target=self.worker, daemon=True).start()
            assert isinstance(self.listener.address, tuple)
            address, port = self.listener.address
            print(f"Waiting for connections ({address}:{port})")
            while True:
                try:
                    conn = self.listener.accept()
                except ConnectionError as e:  # the peer left before being accepted
                    print(f"Rejected a connection: {type(e).__name__}")
                    continue
                print(f"Connection ({address}:{port})")
                Thread(
                    target=self.authenticate_and_handle, args=(conn,), daemon=True
                ).start()
        finally:
            self.clean_up()
