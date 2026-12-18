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
- Disk reads and writes are synchronous. Allow extra system RAM for the serialized snapshot and space for two files during replacement. The 512 MiB setting limits retained in-memory recurrent snapshots, not the disk file or transient allocations. A model reload still loads the weights.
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
