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

- Each directory holds a base file `project.q4` and optionally an extension `project-tail.q4`. Creation uses a private temporary file, file sync, atomic replacement and directory sync. Stop the server before deleting both project files to forget it. The next eligible prompt will recreate it.
- Treat the file like the original prompt. It contains token IDs and internal state **without encryption**. Use trusted storage, a directory owned by the current user with mode 0700, and a single writer. The checksum detects damage and does not authenticate an untrusted author.
- The checkpoint precedes the final assistant marker on a 512-token boundary. The prefix must add at least 4,096 tokens beyond the current cache hit. Short continuations keep using memory. Another eligible prefill can replace the prior snapshot. There is no per-client cache isolation within the same server.
- The base stores completed KV pages and pooled indexer groups. Earlier raw indexer keys and position triples are unnecessary across a complete group boundary. State also includes token history, PLE convolution history and all recurrent convolution and SSM buffers. The next token always runs through the model.
- The format checks the executable digest, paths and filesystem metadata of every GGUF shard, selected inference flags, token digest, expected buffer sizes and a chunked SHA-256 checksum. A rebuild or changed shard can cause a cache miss. This is a local cache, not a portable interchange format.
- Writes and default reads are synchronous. Parallel loading can read a checkpoint in advance. Allow extra system RAM for the serialized snapshot and space for two files during replacement. The 512 MiB setting limits retained in-memory recurrent snapshots, not the disk file or transient allocations. Every process loads its own weights.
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

## Cold project resumes

The following opt-in settings target frequent restarts with a previously saved Qwen4 project. The default weight loader and base checkpoint still work separately.

```sh
export OCAK_QWEN4_LAZY_EXPERTS=1 OCAK_QWEN4_PROJECT_TAIL=1
```

With lazy expert loading and an existing project file, Ocak reserves its usual expert buffers and initializes the dense weights. For batches smaller than 32 tokens it reads the GPU router's chosen expert IDs back to the CPU. Six workers read any missing slices of the gate, up and down tensors from the open GGUF shards. They write directly into coherent host buffers or use the Vulkan upload queue for resident weights. The GPU uses those same IDs for inference. Every layer tracks its own loaded slots. A batch of 32 or more fills the remaining slots in each layer before the grouped operations. There is no separate weight service. The storage and synchronization costs move into the first uses of each expert, which can slow subsequent tokens and edited questions. The setting does not reduce required GPU memory.

The tail setting saves an additional recurrent snapshot up to the assistant boundary when a new aligned base is written. The extension stores only the additional KV rows, indexer data and recurrent state including token history. It includes the unfinished pool's raw keys and positions when needed. Its key is the SHA-256 digest of the base header, including the base checksum. A request loads the base first and can use the extension only if its prefix, model, base and layout match. An edited question can therefore use the aligned state. Both files contain private, unencrypted data. A stale extension may remain on disk until replaced or deleted. Keep a single writer per project.

### Reproducing the cold measurements

Use the frozen fixture instructions above, with the current `ci/project_bench.py` copied into the fixture. The benchmark requires Linux, `posix_fadvise` and util-linux `fincore`. Use a dedicated test model directory and stop other users of these files before testing. The cold option evicts the selected files from the system page cache, which can slow other processes that use the same files. No system-wide flush or privileged command is needed. It verifies zero resident bytes per file before starting the timer. OS libraries, shader caches and the SSD controller can remain warm.

```sh
export OCAK_QWEN4_GROW=0 OCAK_QWEN4_LOAD_WORKERS=2 OCAK_QWEN4_LOAD_KEEP_MB=2304
export OCAK_QWEN4_PB=512 OCAK_QWEN4_VRAM_EXPERTS_MB=7000 OCAK_QWEN4_GTT_EXPERTS_MB=14400
export OCAK_QWEN4_LAZY_EXPERTS=1 OCAK_QWEN4_PROJECT_TAIL=1
python3 "$fixture/ci/project_bench.py" --server target/release/ocakd --models "$MODELS" \
    --out "$fixture/cold" --tokens 65536 --restarts 10 --cold-files --followups-at-ends > "$fixture/cold.jsonl"
```

### RX 6750 XT measurements with Q4_K_XL

Full restarts, measured from process launch through the first visible text, include the first HTTP request, model loading, state restoration and suffix evaluation. Every restart used a new process after waiting for the old one to exit. Cold runs started with zero resident bytes across the two GGUF shards, test binary and all applicable checkpoint files. Storage reads are per-process medians through the first complete answer, measured via Linux /proc. The runs were sequential and sample sizes are small.

| Test | Trials | Restored tokens | Storage GiB | First text median (range), s | Complete answer median, s |
|---|---:|---:|---:|---:|---:|
| Cold, previous build 0f36385 | 3 | 65,536 | 23.19 | 10.69 (10.45–25.24) | 10.77 |
| Cold, lazy experts only | 3 | 65,536 | 11.30 | 7.99 (7.91–8.13) | 8.37 |
| Cold, lazy experts and tail | 10 | 65,556 | 6.53 | 4.42 (4.30–5.52) | 4.97 |
| Cold, changed question | 3 | 65,536 | 11.75 | 8.26 (8.17–8.27) | 8.67 |
| No eviction, lazy experts and tail | 3 | 65,556 | 0.12 | 3.43 (3.36–3.80) | 3.84 |

The frozen 65,561-token prompt and its expected answer were unchanged. The edit was the 65,563-token tail_edit case. The first run with no snapshot took 239.25 seconds, including writing 905,281,664 bytes for the aligned state and 66,676,944 for the extension. Tests used two load workers, 2304 MiB mmap budget, fixed capacity 66,560 and the default dense upload path. The optional OCAK_QWEN4_PRIME_DENSE experiment was left unset.

In the prior build, the three cold runs read essentially the same amount, but the main weight loop varied from 8.50 to 23.29 seconds. This is consistent with varying effective I/O and transfer rates. The measurements do not identify a unique cause of the SSD or host stalls. With lazy experts and a matching tail the model load median was 2.30 seconds. Base checksum verification overlapped loading. The two restores together added a median 0.24 seconds on the request path.

The target here is the first short answer. The first edited question within the same process took 4.14–4.20 seconds to start answering and the first longer tool follow-up took 7.02–7.46 seconds as more experts were loaded. The next tool follow-up took 1.66–1.67 seconds. Keep eager loading for workloads that prioritize sustained decoding over startup. These figures do not predict a machine reboot, a changed project prefix, long completions or storage under contention.

## Background expert loading during generation

Use `OCAK_QWEN4_BACKGROUND_MB` together with lazy experts and a saved project. A value of 0 or an unset variable keeps the original on-demand behavior. A positive value enables background reads and limits how much completed work the executor may install per single-token step. The limit rounds up to 16 MiB chunks and caps at 192 MiB. This setting does not change model quantization, routing, sampling, context capacity or expert placement.

Four CPU workers read missing gate, up and down slices from the original GGUF shards. Single-token decoding starts the queue after prompt evaluation. Up to 12 jobs can be queued, active or awaiting installation, with up to 192 MiB of staged weight data in total. The workers never submit GPU commands or modify live buffers. Between tokens, the executor polls without waiting for unfinished reads and installs ready slices into the usual GTT or VRAM slots. It checks the missing mask again because a foreground request can win the race. A failed background read leaves demand loading available. No further work is scheduled while generation is idle, though already submitted jobs can finish.

This shifts storage reads toward the beginning of a long response. The actual uploads take time between tokens, and a short response may finish before the model is fully populated. Once all slots are present the executor can skip per-layer routing readbacks. With `OCAK_QWEN4_TIMINGS=1`, the background completion line reports the number of decode steps since scheduling began, bytes installed by the queue and remaining missing slots. A zero remaining count indicates complete coverage. Both prefill and generation can also populate slots directly.

### Measuring sustained decoding

Use the frozen fixture and cold settings above. Copy **both** current Python scripts into its ci directory, leaving the frozen Rust files intact. Set the loader flags before creating the first checkpoint. For each configuration use a fresh output directory.

```sh
cp ci/coding_bench.py ci/project_bench.py "$fixture/ci/"
export OCAK_QWEN4_LAZY_EXPERTS=1 OCAK_QWEN4_PROJECT_TAIL=1
export OCAK_QWEN4_BACKGROUND_MB=96
python3 "$fixture/ci/project_bench.py" --server target/release/ocakd --models "$MODELS" \
    --out "$fixture/stream" --tokens 65536 --restarts 3 --cold-files \
    --followups-at-ends --decode-tokens 512 > "$fixture/stream.jsonl"
```

The client starts another cold process per long trial. It changes only the question at the end of the document and requests a fixed numeric sequence with greedy decoding. The 65,565-token prompt reuses the 65,536-token base, leaving 29 prompt tokens to evaluate. The short 65,561-token prompt also reuses the 20-token extension. The numeric stream is a throughput probe. It does not evaluate programming accuracy. The client checks the generated prefix and token count. Server `predicted_per_second` includes the loading period during decode. Client `marks` are seconds from the HTTP request to each visible content event. Only interpret them as token windows when there is one event per token. For a window of 128, use 127 divided by the elapsed time between the first and last event.

### Measured 512-token generation on the RX 6750 XT

The table shows medians of three independent cold process launches per mode on the same release binary, checkpoint and Q4_K_XL shards. All files used for the cold test had zero page-cache residency before each launch. All three modes generated the same 512 tokens. Rates are tokens per second. P95 measures the 95th percentile of time between visible events in each run, then takes the median across runs.

| Mode | First text (s) | First 128 | All 512 | Last 128 | Launch through completion (s) | P95 gap (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Eager | 12.35 | 31.76 | 30.76 | 29.86 | 29.00 | 41.09 |
| Lazy | 8.17 | 11.91 | 17.17 | 20.38 | 38.15 | 102.76 |
| Background, 96 MiB | 8.66 | 9.49 | 19.55 | 29.83 | 34.73 | 148.59 |

All three 96 MiB trials installed 11.30 GiB via the background queue and reached zero missing slots at step 133. The initial 128 tokens were slower than lazy loading. The next 128 ran at 30.05 tokens/s. This strategy also reads more data for a 512-token request, about 26 GiB per process including readahead and overlapping reads. In one-off tuning runs, 48 MiB reached full coverage at step 251 and 192 MiB at step 72. At 192 MiB the P95 gap grew to 191 ms. The local launcher uses 96 MiB as a compromise. The source default is off.

For the original short question with the exact extension hit, ten cold restarts reached first text in 4.32–5.48 s (median 5.13 s) and the two-token response completed in 4.92–6.09 s (median 5.72 s). The changed question used for the longer stream started answering in 8.56–9.05 s. The restart target refers to first visible text after process launch. It excludes the first build of the project checkpoint. Results apply to these prompts and this hardware, with no machine reboot or controller cache flush.

### Adaptive expert transfers

Set `OCAK_QWEN4_TARGET_MS` to a positive integer alongside lazy expert loading and a nonzero `OCAK_QWEN4_BACKGROUND_MB`. Leaving it unset or setting it to zero keeps the fixed schedule. Either mode uses the same foreground fallback and expert residency tracking.

Adaptive mode runs the single-token forward pass first, including any required reads. It spends spare time installing ready chunks, checking elapsed time plus the estimated next installation cost before each chunk. The previous per-step transfer limit still applies. The read queue shrinks by half on an over-budget step and grows by at most one job per step as load falls. Foreground time and installation cost use exponential moving averages with a 25% weight on the latest sample. After seven steps without progress, one ready chunk may exceed the budget to keep the loader moving. The scheduler never sleeps. Required reads, an unexpectedly expensive installation and client overhead can all push a gap past the target. Set `OCAK_QWEN4_TIMINGS=1` to inspect foreground time, transfer time, chunks and the read window per step.

For the comparison, use the same frozen fixture and 512-token command above with separate output directories and different target settings. The client records first-128 gap statistics when it receives one content event per token. P95 uses nearest rank and standard deviation uses all 127 gaps. The final 256-token rate measures the 255 intervals between tokens 257 and 512. Check the server's background completion step before interpreting this as fully loaded throughput.

### Adaptive results on Q4_K_XL

The local RX 6750 XT profile uses a 100 ms soft target, 96 MiB transfer cap and 7100 MiB VRAM expert budget. This gives 18 cache slots per host layer on this model, up from 16 at 7000 MiB. VRAM headroom is small on the 12 GB card. The 18-slot fixed control isolates the scheduler change. Both 18-slot modes use the same release executable, prompts and checkpoint. The prior build is commit `809913e`. All completed long trials produced the same 512 tokens with zero missing expert slots by the end.

Medians of independent cold launches follow. Gap statistics cover just the first 128 tokens, so the P95 column differs from the full-stream P95 above. Rates are tokens per second. First text and completion times include process launch.

| Mode | Runs | First text (s) | First 128 | P95 (ms) | Std. dev. (ms) | Gaps >125 ms | All 512 | Last 256 | Last 128 | Completion (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior build, 16 slots | 2 | 8.29 | 9.28 | 177.26 | 44.57 | 48.50 | 19.28 | 29.97 | 29.71 | 34.84 |
| Fixed, 18 slots | 3 | 8.89 | 9.34 | 184.23 | 46.57 | 45.00 | 19.89 | 31.90 | 31.60 | 34.18 |
| Adaptive, 18 slots | 3 | 8.65 | 9.65 | 150.07 | 32.88 | 13.00 | 18.04 | 32.07 | 31.65 | 38.00 |

Adaptive loading finished at steps 210–218, compared with 133 for fixed. It reduced the frequency of long gaps at the cost of slower generation in the second 128 tokens (median 17.73 versus 32.11 tokens/s). Increasing the expert cache accounts for most of the sustained speed gain over the prior build. A single foreground step took 835 ms before any speculative work was queued, giving an 836 ms gap in the third adaptive trial. The median of per-run maxima also rose from 289 to 389 ms. Use fixed scheduling when completion time matters more than typical early pacing.

One-off trials at 16 slots and 65, 80, 100, 110 and 125 ms finished loading at steps 422, 301, 226, 191 and 175 respectively. The two smallest budgets left loading work in the final 256 tokens. The 100 ms setting was chosen to leave the last 256 clear while favoring early pacing. This is a local tuning result on one numeric sequence. It does not imply a bound on response time for arbitrary code generation.

At 18 slots with adaptive scheduling, the ten completed exact-prompt cold restarts reached first text in 4.41–6.73 s (median 5.21 s). One additional launch was interrupted by SIGTERM during startup and produced no timing. The three changed-question restarts took 8.59–9.63 s and sustained 32.06–32.18 tokens/s over their final 256 tokens. The benchmark verified zero resident bytes for both GGUF shards, both checkpoint files and the executable before every measured launch. All timings exclude initial checkpoint creation.

### Raising the transfer limit after 128 decode steps

For a project with deferred experts, run the adaptive profile above with the following overrides.

```sh
export OCAK_QWEN4_VRAM_EXPERTS_MB=7100
export OCAK_QWEN4_BACKGROUND_MB=96 OCAK_QWEN4_TARGET_MS=100
export OCAK_QWEN4_AFTER_128_MB=192
```

This changes the installation ceiling from six to twelve 16 MiB jobs starting at single-token decode step 129. The counter belongs to the background load, so a subsequent request on the same executor continues the count. Prefill and checkpoint restore do not increment it. The adaptive controller retains its estimates, the 100 ms soft budget and the twelve-job staging limit. It can still install fewer chunks or none at all. The read window grows by at most one job per step. The setting is ignored in fixed mode. Values round up to a whole job and are capped at twelve jobs. An unset, zero or smaller limit keeps the original schedule.

For comparison, repeat the cold 512-token benchmark with `OCAK_QWEN4_AFTER_128_MB=0`. Use `OCAK_QWEN4_TIMINGS=1` to see the active cap and actual chunks at each step. The client's second-window gap statistics include the transition from token 128 to 129. Its second-window rate uses the 127 intervals within tokens 129–256 to match the first-window convention.

#### Q4_K_XL results on the RX 6750 XT

Four alternating pairs used the same release binary, 18-slot configuration, 64K checkpoint and 512-token numeric continuation. Both schedules began with the same 96 MiB cap. Before each launch the client verified zero resident bytes for the executable, two model shards and two checkpoint files. All outputs were identical and all loads finished with zero missing experts. The table gives medians.

| Measure | Current adaptive | 192 MiB after step 128 |
|---|---:|---:|
| Launch to first text (s) | 8.49 | 8.36 |
| First 128 (tokens/s) | 10.01 | 9.97 |
| First 128 P95 gap (ms) | 131.4 | 136.2 |
| Gap from token 128 to 129 (ms) | 99.6 | 92.5 |
| P95 gap for tokens 129–256 (ms) | 95.9 | 98.6 |
| Time from token 128 to 256 (s) | 7.08 | 6.94 |
| Loading completion step | 210.5 | 185.5 |
| Engine time after step 128 through loading completion (s) | 5.62 | 4.72 |
| Final 256 (tokens/s) | 32.12 | 32.12 |
| Final 128 (tokens/s) | 31.68 | 31.67 |
| Launch to completion (s) | 36.25 | 36.09 |

Engine time sums the foreground and transfer timers from step 129 through the final background step. This excludes sampling and streaming. The higher limit front-loaded more work. It took 1.84 s of this interval to process ready chunks and schedule reads, up from 1.71 s. In exchange, full coverage arrived earlier in every pair. Median completion improved by 0.16 s, with two pairs faster and two slower. The repeated trials support earlier expert availability but do not establish a reliable end-to-end speedup. The higher limit remains opt-in.

All four accelerated long trials reached first text in 8.26–8.96 s and decoded the final 256 tokens at 32.11–32.18 tokens/s. Shorter windows can dip below 32.

The five completed short exact-prompt restarts with the higher limit reached first text in 4.33–6.39 s (median 4.71 s). One additional launch received SIGTERM before first text and was replaced. These short requests end before the higher limit applies.

### Predictive expert caching on Unix

`OCAK_QWEN4_PREDICT_STEPS` enables project-specific read-ahead with lazy experts and adaptive background loading. It defaults to zero (disabled). A positive value sets the prediction horizon in decode steps, capped at 16. The experiment uses the 96 MiB adaptive control with `OCAK_QWEN4_AFTER_128_MB=0`.

* Creating the base checkpoint still uses normal prefill. The first successful base restore starts learning. While the demand path reads the router's top IDs, the predictor records the first observed decode step for each layer and expert. IDs already seen during prompt processing are excluded from prediction. Layers with all weights installed need no additional GPU readback.
* At step 128 the executor atomically replaces `project-routes.q4` in the same private directory. The profile stores a one-byte timing code per expert per layer, plus the checkpoint header. It uses the project identity, expert count, base length, prefix digest and checksum. Missing, mismatched and corrupt profiles fall back to learning. A short run that never reaches step 128 leaves the previous profile intact. The observation window counts single-token forwards across the restored executor, so it can span requests. Like the other project files, the profile is unencrypted. Delete it with the other files when forgetting a project.
* On a subsequent restore the first prediction window overlaps the final prompt segment. Each decode step advances the window. Two CPU workers read predicted gate, up and down tensor slices into reusable scratch buffers to populate the OS file cache. The executor skips already installed slots and limits outstanding speculative reads to 512 MiB. It neither pins these pages nor waits for a successful read. Unused predictions can increase disk traffic. The normal demand path and live router still control the weights used for inference.
* With `OCAK_QWEN4_TIMINGS=1`, the server reports profile hint count and requested read-ahead bytes. Neither is a measured page-cache hit count. The cold benchmark also evicts the profile when present. For paired trials, retain a copy after one training run and restore that same private file before each cold launch, including the control. Use one server at a time.

#### Predictive profile on the RX 6750 XT

The local experiment uses the following overrides with the lazy project profile above. The default predictor remains off.

```sh
export OCAK_QWEN4_VRAM_EXPERTS_MB=7310 OCAK_QWEN4_GTT_EXPERTS_MB=14400
export OCAK_QWEN4_BACKGROUND_MB=96 OCAK_QWEN4_TARGET_MS=100
export OCAK_QWEN4_AFTER_128_MB=0 OCAK_QWEN4_PREDICT_STEPS=4
```

This fits 21 expert cache slots per host layer on this card, leaving little VRAM for other applications. A slot count of 19 sustained about 30.6 tokens/s on the changed stream, and 20 sustained about 31.5. Both schedules use the same 21 slots in the final comparison. Use `OCAK_QWEN4_PREDICT_STEPS=0` for the adaptive control.

The training request asked for integers 1 through 999 after the frozen Rust excerpt. Its 10,352-byte profile contained 1,551 first-use hints. Repeat trials use the same question. Changed trials start at 101, retaining the same Rust source and base checkpoint. The two questions leave 29 and 31 uncached prompt tokens respectively. Scoring checks the actual greedy sequence including whitespace, with a matching 512-token control per question. This is a timing probe on two related continuations. It does not measure coding accuracy or performance on unrelated tasks.

After closing a competing WebGL workload, we ran two cold pairs in opposite orders per question. The table shows medians. First text includes launch, model load, restore and prompt processing. P95 measures the first 127 visible gaps. Sustained throughput covers the last 256 tokens. All six files (two GGUF shards, executable, base, tail and profile) had zero verified page residency before each process launch. Each continuation matched its control exactly.

| Question | Read-ahead | First text (s) | First 32 tok/s | First 128 tok/s | P95 (ms) | Launch to token 128 (s) | Sustained tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Repeat | Off | 8.61 | 8.35 | 9.85 | 135.5 | 21.51 | 35.75 |
| Repeat | 4 steps | 8.59 | 10.01 | 10.61 | 111.4 | 20.56 | 35.69 |
| Changed | Off | 8.99 | 7.17 | 9.32 | 193.3 | 22.67 | 32.38 |
| Changed | 4 steps | 8.82 | 8.98 | 10.05 | 133.6 | 21.46 | 32.37 |

The changed-question control included a 590 ms pause. The other changed pair improved from 9.91 to 10.03 tok/s for the first 128. Only 46 of the training hints matched the same first-use step on the changed sequence. The repeat matched 1,494–1,506. These small samples leave uncertainty about the gain on new prompts. A two-step probe reached 10.74 tok/s for the repeat and 9.75 for the change. The local launcher uses four steps.

The ten long runs, including two-step probes, reached first text in 8.20–9.28 s and sustained at least 32.33 tok/s. Three exact short restarts took 4.49–5.59 s. Sampled free VRAM fell to 333 MiB. Earlier trials with uncertain desktop activity included 10.11 and 10.62 s first-text times at the same four-step settings. The initial training restart with the smaller 18-slot cache took 17.96 s, including 12.06 s in model loading before the predictor ran. The final session measures a trained profile. It does not establish a guaranteed restart bound or isolate WebGL as the cause of earlier delays.

### Optional persistent hot weights (Unix, Qwen4 Vulkan)

Use the adaptive predictor settings above, including a private project directory, lazy experts and four prediction steps. Keep the executable, model shards, aligned prompt prefix and pack size unchanged. The feature is off by default. Choose a mode with `OCAK_QWEN4_HOT` when starting the server.

1. Create a base checkpoint with a long prompt. Allow at least 129 generated tokens on each subsequent training request that restores the base.
2. Use `learn` to accumulate scores across representative restarts. Each observed prompt route adds 8 points. Routes in decode steps 1–16 add 4, steps 17–64 add 2 and steps 65–128 add 1. Scores saturate at 255 and lose a quarter, rounded down, before each training request. Only layers still reporting deferred routes contribute.
3. Use `build` for the final training restart. At decode step 128 it saves the updated scores and synchronously packs the highest scoring experts from GGUF. Allow time for the write and fsync. This can cause a pause during training.
4. Use `read` on normal restarts. Six workers verify each expert's gate, up and down weights before publishing them. Missing or late weights follow the normal demand path. The predictor skips speculative reads for available weights. The executor releases the pack at step 128 or when the predictor is dropped. Set `OCAK_QWEN4_TIMINGS=1` to see the pack size and bytes used by foreground requests, including prompt processing.

`OCAK_QWEN4_HOT_MB` sets the file budget in MiB (default 1024, range 1–2048). Allow approximately that much additional host RAM and twice the disk budget during replacement. The private directory contains unencrypted model weights in `project-hot.q4` and route scores in `project-heat.q4`. Keep both local. Writes replace files atomically. Updating the scores invalidates an older pack when the digest changes. Rebuild after further learning. The pack header binds the model, binary, prefix, scores and budget. Each expert checksum also covers its layer and ID. This detects accidental damage. Only use a trusted directory.

With the same adaptive launch environment, run `python3 ci/hot_bench.py --server /path/to/ocakd --models /path/to/models --out /new/private/results` on Linux. It uses a fresh checkpoint, two training prompts and eight cold processes. It restores identical predictor hints before each measured run. Compare generated answers for each question across modes. Open-ended streams have no scoring oracle. Rates require one content event per token.

#### RX 6750 XT, Q4_K_XL, 65,536 restored tokens

We measured two cold starts per mode and question in opposite orders, 16 measured processes in total. The executable and both shards, base and tail, predictor profile, scores and pack all had zero verified page residency before launch. The initial Rust fixture took 245.25 s to first text. Both modes used four-step prediction with the same frozen profile per configuration. The training questions used addition and XOR. The measured questions requested Rust rotations and translation of x86 rotations to C. All paired 512-token answers matched after stripping surrounding whitespace. This checks consistency, not program correctness.

Medians below use launch to first text, 127 gaps for the first 128 tokens and 255 gaps for the final 256. P95 is the first window's inter-token gap in milliseconds. T128 includes process launch.

| Prompt | Mode | First text s | First 128 tok/s | P95 ms | T128 s | Sustained tok/s |
|---|---|---:|---:|---:|---:|---:|
| Rust | Predictor | 12.70 | 25.89 | 46.9 | 17.61 | 26.39 |
| Rust | Pack | 12.55 | 26.00 | 47.1 | 17.43 | 26.40 |
| x86 | Predictor | 12.50 | 29.18 | 46.1 | 16.85 | 26.09 |
| x86 | Pack | 12.56 | 29.22 | 46.0 | 16.90 | 26.15 |
| Compact Rust | Predictor | 9.26 | 9.35 | 138.0 | 22.85 | 28.02 |
| Compact Rust | Pack | 9.41 | 9.45 | 134.2 | 22.84 | 28.00 |
| Compact x86 | Predictor | 8.62 | 9.83 | 121.7 | 21.54 | 27.45 |
| Compact x86 | Pack | 8.53 | 9.77 | 121.7 | 21.53 | 27.50 |

The first configuration used 14,400 MiB GTT and 21 slots per host layer. Its 38 and 46 uncached tokens produced batches of 33 and 41 before the final five tokens. At 32 or more, the loader fills all missing experts in the affected layers. This moved 20.8 GB into prefill, leaving little deferred routing to learn from. The resulting 140.5 MiB pack served about 70–75 MiB per run.

The second configuration used `--compact`, 14,900 MiB GTT and 28 slots. Both questions left 29 tokens to process. The 516-expert file served 886–897 MiB including prefill. The two configurations differ in both prompt and placement. Only compare modes within each configuration. Background loading finished by step 254. Three of four compact pack runs beat 10 s, with a worst case of 10.016 s. No measured run sustained 32 tok/s. The small samples show no compelling advantage over the existing predictor. Leave packing off by default.

### Cache-aware prompt lookup on Qwen4 Vulkan

Enable `OCAK_PROMPT_LOOKUP=1` and keep `OCAK_DISABLE_MTP=1` for this experiment. Lookup proposes continuations from recent matching token sequences. Batched verification checks the proposals against the model. The batched kernels can differ numerically from single-token decode, so check the generated text.

Ordinary single-token forwards pump the deferred expert loader. Verification bypasses that code. To preserve transfer progress, Qwen4 Vulkan waits for background loading to finish before enabling lookup. The executor limits the current token plus drafts to the number of routed IDs the smallest active cache can handle. With eight routed IDs per token and 28 slots the limit is two drafts. Four tokens would require 32 slots. Set `OCAK_LOOKUP_DRAFTS` to lower the limit. This setting does not change external draft models or MTP.

Use `OCAK_MTP_PROFILE=1` for proposal counts. `OCAK_EXPERT_PROFILE=1` reads each cached layer's Vulkan hit and miss counters after prefill, around every 128 generated tokens and at the end. Use it in separate diagnostic runs because readbacks synchronize the GPU. Per-layer fill volume equals the miss count times the sum of the gate, up and down expert sizes. This estimates cache payload, excludes other traffic and includes work on rejected drafts. Hits include reuse within a batch. Direct accesses bypassing the cache are absent from these counters.

To reproduce, use the four-step predictor settings with a 7,310 MiB VRAM expert budget, 14,900 MiB GTT expert budget and 512-token prefill blocks. Run `python3 ci/lookup_bench.py --server /path/to/ocakd --models /path/to/models --out /new/private/results`. It uses compact Rust and x86 translation tasks, one training request, eight alternating unprofiled cold restarts and four diagnostic processes. The launcher verifies zero resident bytes for the executable, shards and checkpoints before each measured run. The two benchmark questions deliberately have repetitive structure. They do not measure general coding quality.

#### RX 6750 XT, Q4_K_XL, 65,536 tokens restored

Each process generated 512 tokens from a 29-token uncached suffix using the same 2,565 predictor hints. The four lookup restarts in the 28-slot comparison took 8.42–8.79 s to first text. One control took 10.42 s. Medians use two runs per mode in opposite order. The first 128 tokens precede lookup. The sustained window uses 255 intervals between the last 256 streamed tokens.

| Task | Lookup | First text s | First 128 tok/s | Sustained tok/s | Accepted / drafted |
|---|---|---:|---:|---:|---:|
| Rust rotation functions | Off | 9.28 | 9.39 | 27.97 | — |
| Rust rotation functions | On | 8.73 | 9.30 | 31.49 | 264 / 318 |
| x86 rotations to C | Off | 8.78 | 9.50 | 27.42 | — |
| x86 rotations to C | On | 8.57 | 9.62 | 30.46 | 244 / 300 |

Separate diagnostic processes gave the following results from the first snapshot at or after 256 generated tokens through completion. The last generated token needs no additional forward pass. Counters cover 28 cached layers and exclude 12 fully resident layers.

| Task | Lookup | Hit rate | Cache fill MiB/output token |
|---|---|---:|---:|
| Rust | Off | 48.21% | 239.4 |
| Rust | On | 50.20% | 253.4 |
| x86 | Off | 46.48% | 247.8 |
| x86 | On | 49.52% | 259.9 |

With lookup, layer 3 had the highest hit rate (66.6% Rust, 69.6% x86) and layer 39 the lowest (34.4%, 31.9%). Extra verified positions increase total lookups even as hit rates rise. Measuring hit rates alone cannot predict the benefit of moving slots between layers.

#### Selected launcher settings

For 32 slots, set `OCAK_QWEN4_VRAM_EXPERTS_MB=7540`, `OCAK_QWEN4_GTT_EXPERTS_MB=14900` and `OCAK_LOOKUP_DRAFTS=2`. This leaves little headroom for desktop workloads. A three-draft probe at 32 slots reached 32.46 tok/s on Rust and 30.34 on x86. Sampled free VRAM reached a low of 221 MiB in that probe. Two drafts gave the better x86 result.

The following medians use two fresh processes per task and mode. The 32-slot controls ran after the lookup measurements, so time drift may affect these differences. The 28-slot experiment above alternated mode order.

| Task | First text with lookup s | First 128 with lookup tok/s | Sustained off | Sustained on | Accepted / drafted |
|---|---:|---:|---:|---:|---:|
| Rust | 8.90 | 9.46 | 29.46 | 32.16 | 270 / 328 |
| x86 | 8.51 | 9.47 | 28.64 | 30.88 | 250 / 306 |

All ten timed lookup restarts across the three configurations reached first text within 9.08 s. The separate 32-slot lookup profiles measured 53.54% Rust and 52.72% x86 hits, with estimated fills of 236.4 and 243.3 MiB per output token respectively in the final window. All measured and diagnostic answers matched the corresponding controls after stripping surrounding whitespace. Empty-project prefill, training, and profiling are excluded from restart timing. The 32 tok/s sustained target was achieved on Rust only. No first-window gain is expected while background transfers run.
