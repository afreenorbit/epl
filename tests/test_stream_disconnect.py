import asyncio
from threading import Event

from anyio import to_thread

from eplai.agent import FootballAgent
from eplai.cancellation import bind_disconnect, disconnected
from eplai.rag.web import scrape_documents
from website.backend.app.routes_agent import AgentStreamResponse


def test_disconnect_before_model_step_skips_provider():
    signal = Event()
    agent = FootballAgent()
    with bind_disconnect(signal):
        stream = agent.stream("Which players are similar?")
        assert next(stream).type == "start"
        assert next(stream).type == "thinking"
        signal.set()
        assert list(stream) == []
        assert agent._client is None
    assert not disconnected()


def test_disconnect_during_scrape_prevents_followup_scrapes():
    signal = Event()
    called = []

    class Provider:
        def scrape(self, url):
            called.append(url)
            signal.set()
            return {"markdown": "Synthetic evidence for a football query."}

    with bind_disconnect(signal):
        scrape_documents(
            [{"url": f"https://fixture.invalid/{i}"} for i in range(3)],
            client=Provider(), min_words=1,
        )
    assert called == ["https://fixture.invalid/0"]


def test_asgi_24_disconnect_cancels_without_waiting_for_another_send():
    async def exercise():
        disconnect = asyncio.Event()
        entered, released = Event(), Event()
        signal = Event()
        frames = []

        def provider():
            entered.set()
            assert released.wait(3)
            assert signal.is_set()

        async def chunks():
            yield "first"
            await to_thread.run_sync(provider)
            yield "second"

        response = AgentStreamResponse(chunks(), signal)

        async def receive():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(frame):
            frames.append(frame.get("body", b""))

        task = asyncio.create_task(response({"type": "http", "asgi": {"spec_version": "2.4"}},
                                             receive, send))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            disconnect.set()
            assert await asyncio.to_thread(signal.wait, 2)
            assert not task.done()
        finally:
            released.set()
        await asyncio.wait_for(task, 2)
        assert b"first" in frames
        assert b"second" not in frames

    asyncio.run(exercise())
