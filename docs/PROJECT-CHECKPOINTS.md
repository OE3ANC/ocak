# Persistent project checkpoints for Qwen4 Vulkan

On Unix, the single-sequence Qwen4 text path can save a project prefix in a private directory. This is opt-in. The in-memory checkpoint cache must also be enabled. Use a separate directory for each project and model, outside any source checkout or shared folder.

```sh
export OCAK_QWEN4_CHECKPOINT_MB=512
export OCAK_QWEN4_PROJECT_DIR="$PWD/private-cache/my-project"
export OCAK_QWEN4_SHORT_PREFILL=1
export OCAK_DISABLE_MTP=1 OCAK_PROMPT_LOOKUP=0
./ocakd --host 127.0.0.1 --port 8090 --models-dir "$MODELS" --max-ctx 66560
```

Restart with the same model, executable, environment and project directory. Send the **full prompt** again. The server verifies the token prefix and restores automatically on a memory miss. It cannot reconstruct a user-visible transcript from the file. Keep project context at the beginning of the prompt. Changing the system message, template, tool inventory or early source can invalidate the saved prefix.

## Lifetime and limits

- Each directory holds one `project.q4`. Creation uses a private temporary file, file sync, atomic replacement and directory sync. Stop the server before deleting a project's file to forget it. The next eligible prompt will recreate it.
- Treat the file like the original prompt. It contains token IDs and internal state **without encryption**. Use trusted storage, a directory owned by the current user with mode 0700, and a single writer. The checksum detects damage and does not authenticate an untrusted author.
- The checkpoint precedes the final assistant marker on a 512-token boundary. The prefix must add at least 4,096 tokens beyond the current cache hit. Short continuations keep using memory. Another eligible prefill can replace the prior snapshot. There is no per-client cache isolation within the same server.
- Only completed KV pages and pooled indexer groups are stored. Earlier raw indexer keys and position triples are unnecessary across a complete group boundary. State also includes token history, PLE convolution history and all recurrent convolution and SSM buffers. The next token always runs through the model.
- The format checks the executable digest, paths and filesystem metadata of every GGUF shard, selected inference flags, token digest, expected buffer sizes and a chunked SHA-256 checksum. A rebuild or changed shard can cause a cache miss. This is a local cache, not a portable interchange format.
- Writes and default reads are synchronous. Parallel loading can read a checkpoint in advance. Allow extra system RAM for the serialized snapshot and space for two files during replacement. The 512 MiB setting limits retained in-memory recurrent snapshots, not the disk file or transient allocations. A model reload still loads the weights.
- Benchmark coverage is limited to Qwen4 Vulkan text chat with MTP and prompt lookup disabled. Other architectures, image prompts and raw completions without the assistant marker do not produce this checkpoint.

## Process restart test

Build with `cargo build --locked --release --bin ocakd`. Use a free localhost port and a **new** output directory. Set placement budgets only when appropriate for the hardware. The example below uses an RX 6750 XT with 12 GiB VRAM and 32 GiB system memory.

```sh
OCAK_QWEN4_PB=512 OCAK_QWEN4_VRAM_EXPERTS_MB=7000 OCAK_QWEN4_GTT_EXPERTS_MB=14400 \
python3 ci/project_bench.py --server target/release/ocakd --models "$MODELS" \
    --out /tmp/ocak-project-run --tokens 65536 --restarts 3 > project.jsonl
```

The client sizes a fixed source excerpt with the model tokenizer once and sends the identical request after terminating and waiting for each server. Each trial runs a new daemon. There is no generation warm-up. Input sizing precedes the first request only, so compare request TTFT across trials. Use launch_to_text_s to measure the restart experience including startup. The first call loads model weights lazily. Subsequent edited questions and tool results test the restored state in memory.

Use the server log for model loading, GPU capacity growth and the project read, verification and upload phases. Project restore timing excludes model loading and capacity growth. The client reports first text and complete request separately. No system-wide filesystem caches are flushed, so results measure process restart rather than a machine reboot.

## Profiling and parallel loading

Set `OCAK_QWEN4_TIMINGS=1` for cumulative elapsed times from the start of the Vulkan executor constructor. Subtract adjacent `elapsed_ms` values to time each stage. The server's `model_load_ms` also includes work outside the constructor. The benchmark records Linux process storage reads in `process_read_bytes` when available. They include readahead and other files, and exclude page-cache hits.

- `OCAK_QWEN4_LOAD_WORKERS` defaults to 0 for serial weight placement. Values 1 through 8 enable a pool for host-resident expert layers. The main thread uploads dense and device-resident weights. Each worker can use four additional threads per streamed tensor. More workers can increase memory pressure and slow down loading.
- On Linux with glibc the workers use positional reads from the original GGUF shard handles into mapped GTT. The kernel flag `RWF_DONTCACHE` requests eviction of newly read pages so one-use host weights do not displace other cached weights. Short or unsupported reads fall back to copying the full affected range from the mmap. Other platforms use the mmap path.
- `OCAK_QWEN4_LOAD_KEEP_MB` defaults to 0. It budgets whole host expert layers for normal mmap copies, allowing some data to remain in the OS cache on machines with spare memory. This does not pin pages or change expert placement.
- With parallel host loading, a matching private project file up to 1 GiB can be read and checksummed during model load. Allow up to 1 GiB additional RAM until the first restore attempt. The request rechecks file permissions, header, size, layout, token digest and actual token IDs. Larger snapshots use the original synchronous path.
- `OCAK_QWEN4_GROW=0` reserves the entire context on startup. Only use this when the configured maximum fits the device. It avoids reallocating a small initial context before a long restore.

In parallel mode `host_blocked_ms` measures time still waiting on workers after the main loop, while in serial mode it measures host expert loading. `device_expert_ms` is part of main-thread elapsed time. The speculative `checkpoint_read_verify_ms` overlaps model loading. Do not add these times to the total. The restore log measures work left on the request path.

For the 64K comparison against commit `87f06f6`, freeze the source fixture. The input includes Vulkan code that changes between commits. Run from the repository root with the release binary built and MODELS set.

```sh
fixture=$(mktemp -d)
git archive 87f06f6 ci crates | tar -xf - -C "$fixture"
cp ci/project_bench.py "$fixture/ci/"
export OCAK_QWEN4_GROW=0 OCAK_QWEN4_LOAD_WORKERS=3 OCAK_QWEN4_LOAD_KEEP_MB=1536
export OCAK_QWEN4_PB=512 OCAK_QWEN4_VRAM_EXPERTS_MB=7000 OCAK_QWEN4_GTT_EXPERTS_MB=14400
python3 "$fixture/ci/project_bench.py" --server target/release/ocakd --models "$MODELS" \
    --out "$fixture/run" --tokens 65536 --restarts 5 > "$fixture/results.jsonl"
```

### Measured Q4_K_XL restart times

On a Radeon RX 6750 XT with 32 GiB system memory, the prompt contained 65,561 tokens. Every restarted daemon restored 65,536 tokens from a 905,281,664-byte checkpoint and processed the last 25. Times below measure process launch to first visible text, including readiness, lazy model loading and the first request. The client waited for each old daemon to exit before launching a new one. The OS page cache was left alone.

| Configuration | Launch to first text in order (s) | Median (s) | Median model load (s) | Under 10 s |
|---|---|---:|---:|---:|
| Previous build 87f06f6 | 30.44, 23.97, 29.81 | 29.81 | 25.65 | 0/3 |
| 3 workers, 1536 MiB mmap budget | 16.38, 10.16, 10.35, 9.40, 7.47 | 10.16 | 8.61 | 2/5 |
| 2 workers, 2304 MiB mmap budget | 11.01, 24.93, 7.84, 9.44, 6.93 | 9.44 | 7.90 | 3/5 |

The first run of the new binary took 276.54 s to first text, including a 46.47 s weight load, fixture sizing, a 226.23 s prefix prefill and a 1.76 s checkpoint write. The previous build took 257.45 s on its initial run. Treat these as individual observations with different cache conditions.

For the second series, change both loader variables to 2 and 2304 respectively. This series reused the checkpoint and exact 227,629-character Rust excerpt from the first series. The four request hashes and answers matched the baseline in all runs. The median time to the complete first response was 9.52 s with two workers. Checkpoint upload and final verification took a median 143 ms on the request path after overlapping file reads and checksums with model loading. The median storage read volume through the first response was 13.81 GiB with two workers. The two configurations ran consecutively, so cache state and storage throughput can affect the comparison. These measurements do not establish a ten-second upper bound or a speedup for cold machine boots.
