# Disconnect-aware SSE requests

Halfspace observes the ASGI disconnect signal while a synchronous model or tool step is running. It binds a request-local cancellation event to that step. The agent checks the signal before starting a model call or tool, and the web tool checks it between individual scrapes. The SSE response also guards outgoing frames after disconnection. An already-running synchronous provider call must still finish or hit its existing timeout. Other requests and the non-streaming Ask endpoint are unaffected.

## Before and after

The driver runs the original and updated routes over real loopback HTTP. It substitutes controlled model, search and scrape responses. In the mid-search case, it closes the client after the search has started, awaits the server's disconnect signal, and releases the controlled search 25 ms later. It then records whether further provider calls were started and when the request truly finished. No paid calls are made.

| Scenario | Original | Disconnect-aware |
| --- | ---: | ---: |
| Calls started after disconnect at the first event, across eight requests | 7 | 0 |
| Calls started after disconnect during search, across eight requests | 24 | 0 |
| Median request release after a mid-search disconnect | 365.7 ms | 92.3 ms |
| Connected clients receiving answer and done | 8/8 | 8/8 |

The two updated requests whose first-event model call had already started before the disconnect were allowed to finish. The benchmark counts only calls started after the server observed the disconnect. The release figures are properties of the controlled provider timings, not estimates of real hosted model timeouts.

[![Halfspace benchmark showing work avoided when SSE clients disconnect](../docs/screenshots/stream-disconnect.png)](../docs/screenshots/stream-disconnect.png)

## Reproduce

Install the Halfspace web and development dependencies plus HTTPX. Export the original code to a separate directory, then run each variant in its own process.

```sh
git archive --format=zip -o ../sse-baseline.zip 7398988
python -m zipfile -e ../sse-baseline.zip ../sse-baseline
python experiments/stream_disconnect.py --target ../sse-baseline --variant baseline --output experiments/results/stream-disconnect-baseline.json
python experiments/stream_disconnect.py --target . --variant disconnect_aware --output experiments/results/stream-disconnect-aware.json
```

Read the [baseline samples](results/stream-disconnect-baseline.json) and [updated samples](results/stream-disconnect-aware.json) for the individual provider-call sequences.
