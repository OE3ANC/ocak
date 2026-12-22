# Updating the Qwen4 checkpoint fork

The first parent of merge e7e3351 is the deployed fork bb2f5b2. The second parent is upstream v0.14.0 (a348007). Keep the upstream tag as a real merge parent so Git can find the shared base on the next update. Keep benchmark changes in a separate commit. Use a new integration branch per release and record the actual binary hashes.

## Review the boundaries

- In `engine.rs`, keep upstream turn handling and dispatch checkpoint operations to `engine/project_resume.rs`. Qwen4 branch snapshots cover recurrent state and rely on one live KV sequence. Parking or swapping that sequence under the snapshots would invalidate them. Keep upstream hybrid slots available outside this mode when supported by the executor.
- In `qwen4_vk.rs`, leave load planning and threaded snapshot reads in `qwen4_vk/startup.rs`. Choose deferred mode before budgeting for an extra staging set. Fresh prefill may overlap copies using upstream's second staging set. A lazy restart needs demand reads before any consumer can copy a missing expert.
- Keep prediction, routing fills and background transfers in `qwen4_vk/deferred.rs`. Preserve the same expert IDs across multi-token, split submission and ordinary decode paths. Keep project identity, validation, hot weights and routing files in `qwen4_vk/project*`. Never bypass model or executable identity checks to reuse another build's checkpoint.
- Keep lookup limits local to prompt lookup. Check external draft, DFlash and MTP handling separately when upstream changes speculative decoding.
- Review with `git diff --stat v0.14.0 HEAD` and `git show --remerge-diff e7e3351`. For future merges, optional `git -c rerere.enabled=true merge --no-ff --no-commit <tag>` records conflict resolutions when followed by `git -c rerere.enabled=true rerere` after resolving conflicts. Review reused edits before staging them.

## Repeat the comparison

Use a full Git checkout containing fixture commit 87f06f6. Build both releases with the same compiler, backend and release flags. Use separate copies of the binaries that are not serving traffic. Run from a clean environment with the GPU idle. The supplied profile targets a 12 GiB GPU with 32 GiB host RAM and leaves very little graphics headroom.

```bash
cargo fmt --all -- --check
cargo test --locked --release -p ocak-engine --lib
python3 -m unittest discover -s ci -p 'test_*.py'
ci/qwen4_64k.sh --baseline /path/to/old --candidate /path/to/new \
  --models /path/to/two-shard-model-directory --out /new/private/results
```

Linux and util-linux fincore are required. The runner requests file-specific page eviction and checks zero resident bytes for the executable, model shards and applicable project files. This leaves driver and OS caches outside the experiment. Keep logs and snapshots private. Each build creates its own checkpoint from the same 65,561-token prompt and trains its predictor once. Four independent launches replay the frozen routing profile in Rust, x86, x86, Rust order. A compact edit leaves 29 uncached tokens. The runner checks full 512-token streams, background completion, lookup activity and predictor hints. Compare answer hashes as well as rates. The repetitive prompts measure throughput. Use separate functional questions for correctness.

For promotion, repeat in reverse build order, examine outliers, and compare the no-checkpoint defaults too. Time to first text includes process startup, model load, restore and the new prompt suffix. Measure full prefill from the server prompt timing and steady decode from the last 256 streamed tokens. A faster prefill alone does not establish a faster restart.

Use `--no-lookup` for a control if one answer is more repetitive. Add `--check-branches` to separately enforce turn reuse, prefix reuse and strict answer formatting on five short prompts. Inspect `branch.jsonl` for a formatting failure even if the numeric value is correct.
