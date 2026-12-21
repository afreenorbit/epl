"""Replay real SSE routes with a deterministic Groq client and HTTP provider stubs."""

import argparse
import json
import platform
import sys
from pathlib import Path
from statistics import median
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx

TRACE = {}


class Record:
    def __init__(self, scenario):
        self.scenario = scenario
        self.search_started = Event()
        self.release_search = Event()
        self.disconnected = Event()
        self.finished = Event()
        self.disconnect_at = None
        self.finished_at = None
        self.calls = []

    def provider(self, kind):
        self.calls.append((kind, perf_counter()))


class TraceDisconnect:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        name = parse_qs(scope["query_string"].decode())["q"][0]
        record = TRACE[name]

        async def track():
            message = await receive()
            if message["type"] == "http.disconnect":
                record.disconnect_at = perf_counter()
                record.disconnected.set()
            return message

        try:
            await self.app(scope, track, send)
        finally:
            record.finished_at = perf_counter()
            record.finished.set()


class Model:
    def create(self, **kwargs):
        name = kwargs["messages"][1]["content"]
        record = TRACE[name]
        tool = SimpleNamespace(id="fixture-search", function=SimpleNamespace(
            name="search_football_web", arguments=json.dumps({"query": name, "limit": 3}),
        ))
        if "tools" in kwargs:
            record.provider("model_gather")
            sleep(.025)
            message = SimpleNamespace(content=None, tool_calls=[tool])
        else:
            record.provider("model_answer")
            sleep(.025)
            message = SimpleNamespace(
                content=json.dumps({"title": "Test answer", "summary": "Controlled answer"}),
                tool_calls=[],
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def anakin_post(url, **kwargs):
    from eplai.rag.web import SEARCH_ENDPOINT
    request = kwargs["json"]
    if url == SEARCH_ENDPOINT:
        name = request["prompt"]
        record = TRACE[name]
        record.provider("web_search")
        record.search_started.set()
        if record.scenario == "during_search" and not record.release_search.wait(5):
            raise RuntimeError("Benchmark did not release search")
        sleep(.065)
        payload = {"results": [
            {"title": f"Source {i}", "url": f"https://fixture.invalid/{name}/{i}",
             "snippet": "A controlled football evidence sentence used to keep this test fully offline."}
            for i in range(3)
        ]}
    else:
        name = urlsplit(request["url"]).path.split("/")[1]
        record = TRACE[name]
        record.provider("web_scrape")
        sleep(.090)
        payload = {"markdown": "A line of synthetic match context and football evidence. " * 9}
    return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: payload)


def measure(endpoint, samples):
    rows = []
    with httpx.Client(trust_env=False, timeout=10) as client:
        for index in range(samples):
            for scenario in ("complete", "after_start", "during_search"):
                name = f"fixture-{scenario}-{index}"
                record = TRACE[name] = Record(scenario)
                started = perf_counter()
                seen = []
                with client.stream("GET", endpoint, params={"q": name, "max_iterations": 1}) as result:
                    result.raise_for_status()
                    for line in result.iter_lines():
                        if line.startswith("event: "):
                            seen.append(line.removeprefix("event: "))
                        if scenario == "after_start" and not line and "start" in seen:
                            break
                        if scenario == "during_search" and not line and "tool_call" in seen:
                            if not record.search_started.wait(5):
                                raise RuntimeError("Expected search to be in flight before disconnecting")
                            break
                if scenario != "complete" and not record.disconnected.wait(5):
                    raise RuntimeError("Server did not observe test disconnect")
                if scenario == "during_search":
                    sleep(.025)
                    record.release_search.set()
                if not record.finished.wait(5):
                    raise RuntimeError("Request was not released")
                after = [kind for kind, at in record.calls if record.disconnect_at and at >= record.disconnect_at]
                rows.append({
                    "scenario": scenario, "calls": [kind for kind, _ in record.calls],
                    "calls_started_after_disconnect": after,
                    "released_after_disconnect_ms": (
                        (record.finished_at - record.disconnect_at) * 1000
                        if scenario != "complete" else None
                    ),
                    "finished_ms": (record.finished_at - started) * 1000,
                    "answer_and_done": {"answer", "done"} <= set(seen),
                })
    return rows


def summarise(rows):
    result = {}
    for scenario in ("complete", "after_start", "during_search"):
        items = [row for row in rows if row["scenario"] == scenario]
        releases = [row["released_after_disconnect_ms"] for row in items
                    if row["released_after_disconnect_ms"] is not None]
        result[scenario] = {
            "requests": len(items),
            "provider_calls": sum(len(row["calls"]) for row in items),
            "calls_after_disconnect": sum(len(row["calls_started_after_disconnect"]) for row in items),
            "answer_and_done": sum(row["answer_and_done"] for row in items),
            "release_after_disconnect_p50_ms": median(releases) if releases else None,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--variant", choices=("baseline", "disconnect_aware"), required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.target.resolve()
    sys.path[:0] = [str(root / "src"), str(root)]
    from fastapi import FastAPI
    from eplai.agent import FootballAgent
    from eplai.rag import web
    from eplai.rag.cache import SlidingWindowRateLimiter
    from website.backend.app import routes_agent
    import sse_delivery

    web.AnakinClient._headers = lambda _: {"X-API-Key": "synthetic"}
    web.ANAKIN_RATE_LIMITER = SlidingWindowRateLimiter(1000)
    web.requests.post = anakin_post
    routes_agent.FootballAgent = lambda **kwargs: FootballAgent(
        client=SimpleNamespace(chat=SimpleNamespace(completions=Model())), **kwargs,
    )
    app = FastAPI()
    app.include_router(routes_agent.router)
    # Reuse only the HTTP server runner. This experiment measures a different workload.
    sse_delivery.measure = measure
    rows = sse_delivery.serve_and_measure(TraceDisconnect(app), args.samples)
    report = {
        "variant": args.variant, "python": platform.python_version(), "paid_calls": 0,
        "rows": rows, "summary": summarise(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
