"""Tests for marker_detector/publisher.py."""

import socket
import time
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client
from threading import Thread

import pytest

from prpl_tidybot.marker_detector.publisher import Publisher
from prpl_tidybot.third_party.constants import CONN_AUTHKEY


def _fetch(address):
    with Client(address, authkey=CONN_AUTHKEY) as conn:
        conn.send(None)
        assert conn.poll(5.0)
        return conn.recv()


def test_stray_connections_do_not_stop_the_server():
    """Probes, silent connections and wrong keys are dropped; clients still work."""
    publisher = Publisher("127.0.0.1", 0)
    address = publisher.listener.address
    thread = Thread(target=publisher.run, daemon=True)
    thread.start()
    assert "timestamp" in _fetch(address)

    socket.create_connection(address).close()  # a bare port probe
    silent = socket.create_connection(address)  # connects and never answers
    junk = socket.create_connection(address)
    junk.sendall(b"GET / HTTP/1.1\r\n\r\n")
    junk.close()
    with pytest.raises((AuthenticationError, EOFError, OSError)):
        Client(address, authkey=b"wrong key")
    time.sleep(0.2)

    assert thread.is_alive()
    assert "timestamp" in _fetch(address)
    silent.close()
