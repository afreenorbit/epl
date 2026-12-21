# Player retrieval and answer evaluation

[See the SSE disconnect benchmark and screenshot](DISCONNECT.md) for the behavior of active requests when the browser closes the stream.

The evaluation uses 397 player profiles in the checked-in 2024/25 snapshot. The 100 labeled queries consist of 60 exact-name questions, 20 aliases or spelling variations, 10 two-player comparisons, and 10 questions whose players are absent from the corpus. The fixture and per-query scores are checked in. These are author-written cases and do not estimate production traffic quality.

## Reproduce ranking

From the repository root in a Python 3.12 environment:

```sh
python -m pip install -e ".[dev]" sentence-transformers faiss-cpu
python experiments/evaluate_retrieval.py --output experiments/results/retrieval.json
```

The first run downloads the pinned MiniLM model. The benchmark uses two PyTorch CPU threads and requires no model API credentials. It warms the FAISS and encoder path before timing. BM25, FAISS, and reciprocal rank fusion all rank the same corpus. BM25 uses accent folding and inverse document frequency. Fusion takes 20 candidates per ranker by default and uses a rank constant of 60. The report includes file hashes, the model revision, timing, and rankings for every query.

| Method | Recall@5 | MRR@5 | All required profiles in top five | Query p95 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 99.44% | 1.0000 | 98.89% | 0.82 ms |
| MiniLM and FAISS | 99.44% | 0.9944 | 98.89% | 33.55 ms |
| BM25 and MiniLM with rank fusion | 99.44% | 1.0000 | 98.89% | 31.80 ms |

Run environment was Windows on an AMD Ryzen 5 PRO 4650U, Python 3.12, PyTorch CPU 2.16, sentence-transformers 5.7, and FAISS CPU 1.16. The latency table describes one local run with 100 queries. Setup time is recorded separately. The small timing difference between dense and hybrid should not be read as an advantage for hybrid.

The aggregate quality difference was effectively zero on this fixture. Every method missed one of the two players in question 85, which describes the Onanas through teams and roles. All three methods returned candidates for all ten absent-player questions. Candidate return rate measures retrieval behavior; a nonempty list still requires the answer stage to check whether it has evidence. A useful next evaluation slice would distinguish same-surname players and include questions about roles or playing styles without an exact name. These results do not measure Halfspace's official-page corpus, live search, or the deployed agent.

## Reproduce the local answer audit

Start Ollama with the locally installed `qwen3.5:4b` model, or specify another local model with `--model`. The script calls a loopback endpoint. Each run reports model tokens, latency, and exact evidence checks, with zero paid API calls.

```sh
python experiments/audit_answers.py --method bm25 --retrieval experiments/results/retrieval.json --output experiments/results/answers.json
```

This checks 16 declared questions, including four with no relevant profile. The output is a set of atomic claims, each citing an integer that maps to a retrieved row. A citation counts as correct when that exact row contains the same player, field, and reported value. Answer correctness requires all requested facts and no extra or unsupported claims. The audit is intentionally scoped to structured claims over the snapshot; it cannot validate arbitrary prose or public-web citations.

| Local audit on the same 16 outputs | Correct answers | Unsupported questions correctly abstained |
| --- | ---: | ---: |
| Raw Qwen 3.5 4B output | 14/16 | 2/4 |
| After filtering claims against the cited row | 16/16 | 4/4 |

The raw model supplied 18 supported citations out of 20 claims. For the two failures, it attached an irrelevant citation to Harry Kane and supplied zero goals for Robert Lewandowski using a row for another player. The filter removes only claims that the cited row cannot verify. On this fixture the two answers then become empty and count as abstentions. The filter can still pass a correctly cited fact about the wrong subject or miss a valid paraphrase. Treat this result as a narrow evaluation of structured factual claims.

An initial strict run scored 13/16 because case 44 asked about Bruno Fernandes' passing and assists but listed only assists in the gold label. The saved report preserves that initial score and regrades the original output with pass completion included. Pass completion was already present in the original prompt. Generation remained unchanged, and the reported median local answer time was 21.26 s including model warm-up effects. The filtering experiment uses the same stored generations. Neither the audit prompt nor the filter is wired into the deployed agent.

## Harder entity and season cases

```sh
python experiments/entity_scope.py --output experiments/results/entity-scope.json
```

The 24-case fixture covers explicit comparisons, player descriptions, seasons outside the snapshot, ambiguous surnames, and comparisons with a missing player. The alternative resolves explicit names and unique surnames, rejects dates outside 2024/25, and refuses incomplete explicit comparisons.

| Measure | BM25 | Entity and season resolver |
| --- | ---: | ---: |
| Complete evidence for explicit comparisons | 6/6 | 6/6 |
| Complete evidence for role descriptions | 2/6 | 0/6 |
| Candidates returned when scope was unsupported or ambiguous | 12/12 | 0/12 |
| Recall@5 across answerable questions | 70.83% | 50.00% |

The resolver is an experimental scope check. It sacrifices coverage when the question describes a player indirectly. The small fixture cannot establish that all ambiguous or unsupported inputs are caught. The deployed Halfspace request path does not use this resolver.

## Server-Sent Events delivery

```sh
python -m pip install -e ".[web]" httpx
python experiments/sse_delivery.py --output experiments/results/sse-delivery.json
```

The local experiment runs Halfspace's actual `/api/ask/stream` route over HTTP/1.1. A controlled agent emits four synthetic events 120 ms apart. The comparison wrapper holds headers and SSE frames until the final body. It models a response buffer without making any claim about the deployed proxy.

| Delivery | Median time to first event | Median time to last event |
| --- | ---: | ---: |
| Streamed | 4.48 ms | 369.53 ms |
| Buffered | 369.13 ms | 369.19 ms |

Both paths delivered all four events in order on five requests. Buffering delayed visible progress by about 365 ms without materially changing when the last event arrived. The report captures client receipt times, so these values measure event delivery over a local HTTP connection with a model substitute.
