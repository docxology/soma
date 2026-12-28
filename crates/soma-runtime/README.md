# soma-runtime

Cross-platform Rust runtime library and CLI binaries for `.soma` bundles, built on top of
[`soma-core`](../soma-core/README.md). Runs on Linux, macOS, and Windows with no Python runtime
dependency.

## Build

```sh
cargo build --release -p soma-runtime
cargo test -p soma-runtime
```

## Binaries

| Binary | Usage | What it does |
|---|---|---|
| `soma-daemon` | `soma-daemon --upstream <http://host:port/v1> [--model <name>] [--bundle <path>] [--bind <host:port>] [--api-key-env <VAR>] [--craft-mode openai\|zebra] [--timeout-secs <N>] [--dim <usize>] [--demo-echo]` | Opens a `.soma` bundle, serves OpenAI-compatible HTTP endpoints and an SSE event stream, routes crafts, and proxies full `messages` (non-streaming, HTTP-only) to any OpenAI-compatible server (Zebra, `llama.cpp`, vLLM, Ollama, `mlx_lm.server`). Returns HTTP `502` on upstream failure, rejects `stream: true` with HTTP `400`, defaults `best_of` to `1` in proxy mode, and requires explicit `--demo-echo` for offline echo testing. |
| `soma-distill` | `soma-distill --source <path> --verifier <cargo\|blender-bmesh\|game-tick> --organ <name> --out <dir> [--bundle <dir>]` | Harvests verified traces into a compact 16 KB associative memory (EGM) artifact. |
| `soma-solve` | `soma-solve --bundle <path> --search <N> --prompt <text>` | Runs multi-candidate search with pre-execution critic pruning and external verification. |
| `soma-review` | `soma-review --bundle <path> <list\|inspect\|approve\|drop> ...` | Inspects, approves, or drops staged candidates in a bundle's review queue. |
| `soma-bench` | `soma-bench [--json]` | Runs pure-Rust microbenchmarks covering adapter batching, radix KV prefix sharing, and kernel IR lowering. |
| `soma-gauntlet` | `soma-gauntlet` | Runs deterministic subsystem checks and emits a `soma.eval_report/0.1` JSON document with a BLAKE3 digest. |

## Library Modules

Key modules in `src/`:

- `pager.rs`: LRU `.craft` file cache, trigger routing, and atomic `manifest.toml` epoch flips/rollbacks.
- `clamp.rs` & `fsm_clamp.rs`: `.handbook` constraint clamping and finite-state-machine token masks.
- `engram.rs`, `span_archive.rs`, `continuum_memory.rs`: Compact associative memory banks and BLAKE3-indexed verbatim disk storage.
- `critic.rs`, `system2_search.rs`, `reality_verifiers.rs`: Pre-execution candidate scoring, search pruning, and external command verifiers.
- `upstream.rs` (default `http` feature): Zero-dependency HTTP/1.1 client for any OpenAI-compatible `/chat/completions` backend (`Content-Length`, `Transfer-Encoding: chunked`, close-delimited responses, Bearer token from env var, optional Zebra `crafts` forwarding, 8 MiB response cap).
- `server.rs` (default `http` feature): Minimal HTTP/SSE server exposing `/v1/chat/completions`, `/v1/soma/state`, `/v1/soma/verdict`, and `/v1/soma/events`.
