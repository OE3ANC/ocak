# Qwen4 coding replay

This test measures interactive latency for a fixed source excerpt followed by short questions. It is a cache regression test. The answer checks cover constants, arithmetic, a small assembly example and recorded tool responses. They do not measure general coding ability or execute tools.

## Checkpoints

Set `OCAK_QWEN4_CHECKPOINT_MB=512` on ocakd to enable the experimental cache. Unset or zero keeps the original logic. The budget limits retained token and state buffer capacities in MiB per engine. It excludes transient copies, container overhead and model memory. A budget smaller than a single snapshot prevents snapshot retention. Use the original mode when memory is tight.

This applies to Qwen4 text prompts with ChatML boundaries and linear state export (Vulkan). It saves the existing pre-assistant snapshot and at most one extra snapshot per prefill. The latter is aligned to 512 tokens, at least 128 tokens before the assistant boundary and at least 512 tokens past the resumed prefix. This leaves space for editing the trailing question without repeatedly interrupting prefill. Checkpoints start at 1024 tokens for the additional split. Existing turn checkpoints may be shorter.

On each request the engine prefers a complete live continuation, otherwise it restores the longest matching saved prefix. It evaluates at least one token for fresh logits. All checkpoints share a single position-indexed attention cache. Divergent descendants must be discarded before overwriting that cache. Oldest snapshots are evicted first. A switch to unrelated input can discard the entire history. These are in-process, single-history checkpoints. They do not survive unloading the model. Image prompts and scratch evaluation invalidate them.

## Reproduce

Build the original commit and this branch with the same compiler, locked dependencies and profile. Save each ocakd binary separately. The following example uses a 16K context and conservative expert budgets for one RX 6750 XT with 12 GiB VRAM and 32 GiB system memory. Other machines may need different budgets. Compare placement in both logs.

```sh
CARGO_PROFILE_RELEASE_LTO=false cargo build --release --locked --bin ocakd
export OCAK_DISABLE_MTP=1 OCAK_PROMPT_LOOKUP=0
export OCAK_QWEN4_PB=512 OCAK_QWEN4_VRAM_EXPERTS_MB=7000 OCAK_QWEN4_GTT_EXPERTS_MB=14400
# Start one server at a time. Stop the first before launching the second.
./original --host 127.0.0.1 --port 18092 --models-dir "$MODELS" --max-ctx 16384
OCAK_QWEN4_CHECKPOINT_MB=512 ./patched --host 127.0.0.1 --port 18092 --models-dir "$MODELS" --max-ctx 16384
```

From this branch in a second terminal, run one replay per server, then compare.

```sh
python3 ci/coding_bench.py > original.jsonl
python3 ci/coding_bench.py > patched.jsonl
python3 ci/coding_compare.py original.jsonl patched.jsonl
```

The client excludes model loading via a separate warm-up. It uses three rounds with distinct system prefixes, deterministic message histories and temperature zero. TTFT is wall time until the first nonempty streamed content delta. Server prefill time and cached tokens are separate measurements. The client records SHA-256 of the entire request. The comparator checks input hashes, token counts, answer regressions and matching case keys. Change `--chars` to vary the source length and increase the server context limit if necessary. Check actual token counts in the JSONL. The early edit must return 47 instead of 32. Changed tool output must return 83 instead of 71.
