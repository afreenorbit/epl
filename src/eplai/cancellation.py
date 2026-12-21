"""Bind an optional stream disconnect signal to an agent step."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event

_signal: ContextVar[Event | None] = ContextVar("stream_disconnect", default=None)


@contextmanager
def bind_disconnect(signal: Event):
    token = _signal.set(signal)
    try:
        yield
    finally:
        _signal.reset(token)


def disconnected() -> bool:
    signal = _signal.get()
    return signal is not None and signal.is_set()
