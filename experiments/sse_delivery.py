"""Measure actual HTTP delivery for live and buffered Halfspace SSE responses."""

import argparse
import json
import socket
import sys
from pathlib import Path
from statistics import median
from threading import Thread
from time import perf_counter, sleep

import httpx
import uvicorn
from fastapi import FastAPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eplai.agent.events import AgentEvent
from website.backend.app import routes_agent

EVENTS = ("start", "thinking", "writing", "done")


class ControlledAgent:
    def __init__(self, **kwargs):
        pass

    def stream(self, question):
        for number, name in enumerate(EVENTS):
            if number:
                sleep(0.12)
            yield AgentEvent(type=name, label="Synthetic test event")


class BufferResponse:
    """Controlled model of a response buffer that flushes after the last body."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        messages = []

        async def collect(message):
            messages.append(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                for buffered in messages:
                    await send(buffered)

        await self.app(scope, receive, collect)


def measure(endpoint, count):
    with httpx.Client(trust_env=False, timeout=5) as client:
        samples = []
        for _ in range(count):
            started = perf_counter()
            received = []
            event_name = None
            with client.stream("GET", endpoint, params={"q": "Synthetic streaming benchmark"}) as response:
                response.raise_for_status()
                headers_ms = (perf_counter() - started) * 1000
                if not response.headers["content-type"].startswith("text/event-stream"):
                    raise ValueError("Expected an SSE response.")
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        event_name = line.removeprefix("event: ")
                    if not line and event_name:
                        received.append((event_name, (perf_counter() - started) * 1000))
                        event_name = None
            if tuple(event for event, _ in received) != EVENTS:
                raise ValueError(f"Unexpected event order: {received}")
            samples.append({
                "headers_ms": headers_ms, "first_event_ms": received[0][1],
                "last_event_ms": received[-1][1], "event_times_ms": dict(received),
            })
    return {
        "samples": samples,
        "median_first_event_ms": median(row["first_event_ms"] for row in samples),
        "median_last_event_ms": median(row["last_event_ms"] for row in samples),
    }


def serve_and_measure(app, count):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(
            app, http="h11", lifespan="off", access_log=False, log_level="warning",
        ))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = perf_counter() + 5
            while not server.started:
                if perf_counter() >= deadline or not worker.is_alive():
                    raise RuntimeError("Could not start the local stream server.")
                sleep(0.01)
            return measure(f"http://127.0.0.1:{listener.getsockname()[1]}/api/ask/stream", count)
        finally:
            server.should_exit = True
            worker.join(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    routes_agent.FootballAgent = ControlledAgent
    app = FastAPI()
    app.include_router(routes_agent.router)
    report = {
        "transport": "loopback HTTP/1.1",
        "injected_interval_ms": 120,
        "paid_api_calls": 0,
        "streamed": serve_and_measure(app, args.samples),
        "buffered": serve_and_measure(BufferResponse(app), args.samples),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({profile: {key: value for key, value in report[profile].items() if key != "samples"}
           for profile in ("streamed", "buffered")})
