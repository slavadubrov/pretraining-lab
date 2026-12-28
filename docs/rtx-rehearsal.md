# One RTX 4090 and an M5 Max on the same packed data

## What ran

Both machines used the [same inventory](../results/rehearsal-data.json), 32,768-entry byte BPE, 125,854,464 tied parameters, 16 layers, length 2,048 and batch 64. Each update predicts 131,072 targets. A uses the early mix, B the time average, and C switches to the science-heavy mix after A's 384th update. Each endpoint covers 67,108,864 targets. Reusing the prefix gives 1,152 scheduled physical updates, 150,994,944 predictions and one extra recovery replay. There are 34,816 distinct rows across all arms. The same row can occur in different arms.

| | Mac reference | PC rehearsal |
|---|---|---|
| Hardware | Apple M5 Max, 64 GiB unified | Ryzen 9 7950X, 16 cores / 32 threads, display-attached RTX 4090, 24,564 MiB |
| Host | Apple Silicon, macOS | Windows, WSL2 Ubuntu 24.04.5, kernel 6.18.33.2, systemd |
| Initial resources | No comparable snapshot | WSL 30.95 GiB RAM, ~28 GiB available, 8 GiB swap unused, ext4 ~904 GiB free before installation |
| Runtime | PyTorch 2.15.0, MPS | uv 0.9.18, CPython 3.14.2, PyTorch 2.15.0+cu132, driver 621.47, CUDA 13.2 runtime, capability 8.9 |
| Precision | BF16 mixed, FP32 parameters and AdamW | Same, deterministic algorithms and cuBLAS workspace `:4096:8` |
| Execution | Microbatch 1, CPU embedding lookup | Microbatch 4, 16 accumulation passes, CUDA embedding and native grouped-query SDPA |
| Training revision | `9193c63` | `903c4c6` based on `19de483` |

The Windows driver advertised CUDA 13.5. The first PyTorch check and even a CPU backward in pytest aborted with `free(): invalid pointer`. The C stack showed WSL's host CUDA library calling a pre-existing Linux 535.309.01 PTX compiler. [Selecting the matching WSL libraries](rtx-4090.md#if-cuda-initialization-aborts-on-wsl) for the process fixed both. No driver installation or machine setting changes were needed. The CUDA preflight reported 22.45 GiB free, passed a repeated native BF16 matrix multiply and matched the tiny FP32 CPU update within 0.000002 maximum absolute error across logits, embedding gradients and updated embeddings. The shared display also uses VRAM. Driver and PyTorch memory counters have different scopes.

The archive matched `476363461d2c896b602894ff27e23fe97191cab08b230ccd20965fe97d0cd790` before extraction. All 12 file checks passed, the manifest matched the repository byte for byte, and the tokenizer matched `32240a2d261880438ad6da3234d07eb1228d63aefa9f85a9c3eb53c3ddf2b04f`. The loader checked little-endian uint16 shapes, token bounds, control IDs, global target-row uniqueness and all eight validation byte counts. The same 24 progress documents were used on both machines. No final evaluation panel was opened.

## Choosing the microbatch

Each independent pilot started at seed 42 in a fresh directory, trained A for 25 updates and passed exact replay of update 2. The three columns cover updates 11–15, 16–20 and 21–25. Seconds per update and input time average all 15. Memory uses process high-water marks. Free memory is the lowest one-second device sample.

| Microbatch or change | Targets/s 1 | 2 | 3 | s/update | Input ms | Allocated / reserved GiB | Free GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 58,915 | 58,907 | 58,979 | 2.2241 | 0.389 | 3.87 / 4.15 | 16.03 |
| 2 | 69,815 | 69,676 | 69,703 | 1.8797 | 0.375 | 5.60 / 6.03 | 14.15 |
| 4 | 74,799 | 74,696 | 74,663 | 1.7542 | 0.382 | 9.06 / 9.47 | 10.70 |
| 8 | 74,799 | 74,851 | 74,860 | 1.7514 | 0.382 | 15.97 / 17.81 | 2.36 |
| 4 + fused AdamW | 74,867 | 74,818 | 74,797 | 1.7517 | 0.406 | 9.06 / 9.47 | 10.71 |
| 4 + native GQA | 75,421 | 75,497 | 75,417 | 1.7373 | 0.441 | 9.06 / 9.23 | 10.94 |

At 8 the gain over 4 was 0.18% in the slowest window and free memory fell by over 8 GiB. Projecting the observed increase to 16 would exceed device capacity. Two independent microbatch-4 trials changed one operation each.

- Enabling fused AdamW in both PyTorch parameter groups gained 0.18%. Maximum absolute differences over 25 steps reached 0.000303 in loss and 0.05439 in gradient norm. The model and optimizer hashes changed. We kept unfused AdamW.
- Passing `enable_gqa=True` to causal SDPA removed explicit K/V head copies. It raised the slowest rate by 1.01% and reduced peak reservation by 244 MiB. All 25 batch hashes, losses, gradient norms, final parameter and optimizer hashes matched the baseline. A fresh run using the implemented flag reproduced that match before resuming. The flag is recorded in checkpoint configuration. The default CPU and Metal paths retain explicit head expansion.

The gain is small and these short pilots do not establish its repeatability on other stacks. One batch transfer per update already takes under 0.03% of training time. GPU utilization approached saturation during updates. Compiling the model, pipelining transfers and changing the gradient reduction order remain untested. Future profiling should isolate the dense vocabulary projection and FP32 cross-entropy allocations, then compare compiled and eager execution on identical batches with restart checks.

## End-to-end results

The RTX 4090 delivered **9.60× the effective throughput** of the Mac on this rehearsal. The [CUDA measurements](../results/rehearsal-cuda.json) and [Mac measurements](../results/rehearsal-mps.json) use scheduled predictions as the numerator. The extra replay costs time but contributes no additional scheduled predictions.

| Metric | M5 Max | RTX 4090 |
|---|---:|---:|
| Two training processes, including overhead | 5 h 55 min 59 s | 37 min 5.16 s |
| Scheduled training | 21,224.88 s | 2,085.00 s |
| Mean seconds per scheduled update, training only | 18.42 | 1.810 |
| Targets/s in training | 7,114 | 72,420 |
| Targets/s including overhead | 7,069 | 67,858 |
| Three consecutive 384-update training windows, targets/s | 7,003 / 7,175 / 7,167 | 75,304 / 72,897 / 69,312 |
| A / B / C suffix, targets/s | 7,049 / 7,162 / 7,183 | 74,701 / 71,254 / 68,535 |
| Memory | 12.08 GiB sampled Metal driver peak | 9.06 GiB peak allocated, 10.22 GiB reserved |
| Average / peak GPU utilization | Unavailable | 92.5% / 99% |
| Average / peak GPU temperature | Unavailable | 66.8 / 70.2 °C |
| Average / peak board power | Unavailable | 382.7 / 405.7 W |
| WSL CPU, mean / peak | — | 3.76% / 15.41% |
| WSL RAM, mean / peak | — | 3.60 / 4.16 GiB |

CUDA timing uses monotonic elapsed seconds. The wall clock jumped in the second pilot, so calendar timestamps are unsuitable for durations. The two processes together took 2,225.16 s, or 2,227.66 s including the intervening baseline comparison. Setup of the environment, independent pilots, final audit and export are separate. The Mac driver samples and CUDA allocator peaks have different definitions.

The logger sampled the whole GPU with WSL's NVIDIA utility at roughly one-second intervals, including idle periods during writes. It paired 2,132 samples with WSL CPU utilization from deltas in `/proc/stat` (idle and I/O wait excluded from busy time), total minus available RAM and swap use from `/proc/meminfo`. CPU percentages cover 32 logical processors. No swap was used. Device memory in use peaked at 13,951 MiB with at least 10,188 MiB free. The display and other device allocations are included. In the JSON, pilot arrays for utilization, watts, temperature, used MiB, CPU percent, RAM GiB and swap KiB give mean and maximum. Event arrays give count, total seconds and mean seconds.

### Overhead and recovery

- Each update spent 0.414 ms on input assembly and transfer on average, already inside the training time. Forty checkpoint writes including hashing and fsync took 106.77 s total, 2.67 s on average. Three restores took 4.55 s and seven validations took 9.71 s. The remaining 19.13 s includes initialization, replay, checks and reporting. Writes dominated the measured overhead. Profile serialization, hashing and disk flush separately before changing durability or cadence.
- The last training window ran about 8% slower than the first. The GPU remained busy and no memory-pressure stop occurred. Temperature and utilization alone cannot explain this drift. Log clocks, throttling reasons and competing desktop workload where available before attributing it to a cause.
- A and B started from seed 42 with identical initial validation scores. Repeating A update 2 from update 1 reproduced batch, learning rate, loss, gradient norm, model and optimizer hashes. A separate process restored A at 25. C restored the step-384 parent in 1.59 s. Its file digest was unchanged, FP32 moments and all eight cursors were checked, and an independent reconstruction matched the first late batch at 385.
- All three verified histories contain 512 ordered batches. The audit reread A, B, C and the parent, validated model and optimizer hashes, checked the full A/C prefix and compared all 24 ordered pool digests against the Mac reference. Reconstructing every contiguous slice against globally unique target rows checks for missing or repeated blocks within an arm. B/C source order matched exactly. Losses, gradient norms and BPB were finite. The largest pre-clip norm was 3.585.

## Validation and generation

![Training loss and validation bits per byte on the RTX 4090](rtx-loss.svg)

The left panel averages 16 updates per point. Training loss reflects the current mixture. The right panel shows the unweighted eight-pool BPB mean at steps 0, 384 and 512. Lines connect measurements only. The nearly overlapping curves are easier to compare by pool. The Mac aggregate retains initial and endpoint BPB but lacks the per-step training losses and step-384 BPB needed to draw comparable curves.

| Validation BPB | Mac A | CUDA A | Mac B | CUDA B | Mac C | CUDA C |
|---|---:|---:|---:|---:|---:|---:|
| Wikipedia | 1.7913 | 1.7925 | 1.7953 | 1.7962 | 1.8196 | 1.8191 |
| Books | 1.5267 | 1.5268 | 1.5254 | 1.5286 | 1.5361 | 1.5359 |
| General Q&A | 1.6841 | 1.6867 | 1.6878 | 1.6856 | 1.7029 | 1.6951 |
| Lessons | 1.7083 | 1.7086 | 1.7024 | 1.7068 | 1.7053 | 1.7026 |
| Code | 1.4289 | 1.4366 | 1.4232 | 1.4343 | 1.4284 | 1.4345 |
| Math and science Q&A | 1.7881 | 1.7859 | 1.7421 | 1.7454 | 1.7183 | 1.7200 |
| Paper bodies | 1.5630 | 1.5637 | 1.5463 | 1.5467 | 1.5340 | 1.5342 |
| Abstracts | 1.7041 | 1.7073 | 1.6590 | 1.6669 | 1.6284 | 1.6267 |
| General mean | 1.6776 | 1.6787 | 1.6777 | 1.6793 | 1.6910 | 1.6882 |

C used **2.41% fewer bits per abstract byte** than B and **0.53% more on the general mean** on CUDA. The Mac changes were 1.84% and 0.79%, respectively. General mean weights the first four pools equally. Three abstracts total only 3,848 bytes. These are descriptive point estimates for one seed on the same small panel. A point estimate over 2% does not establish the protocol's confidence bound. The result is inconclusive for schedule selection, scientific completion quality and downstream use.

The private C export occupied about 506 MB. Offline AutoTokenizer matched 19 probes and control IDs. AutoModelForCausalLM loaded tied Llama safetensors without remote code. FP32 CPU logits matched a fresh lab decoder loaded from C across eight validation prefixes of up to 64 IDs with maximum absolute error 0.00000573 or less (Mac 0.000019 or less). Three greedy 24-token continuations on invented diffusion, temperature and galaxy prompts drifted into unrelated physics terms or repeated generic statements. No five-gram comparison, final-panel test or latency claim was made.

## What fits in 48 hours per seed?

**Time and packed storage fit both scenarios. The data inventory fails both.** Keep microbatch 4, native GQA, deterministic BF16 mixed precision, FP32 unfused AdamW and the existing checkpoint interval for the next pilot. Prefer 16,384 only after the [protocol gates](../PROTOCOL.md) pass on fresh data. Try 4,096 if only its requirements can be met. Neither study was started.

| Updates per endpoint | Physical updates | Unique targets | Scheduled predictions | Measured-rate projection | With 15% allowance | Packed GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 9,216 | 570,425,344 | 1,207,959,552 | 4.94 h | 5.57 h | 1.063 |
| 16,384 | 36,864 | 2,281,701,376 | 4,831,838,208 | 19.78 h | 22.27 h | 4.252 |

Divide scheduled predictions by 67,858 targets/s to scale the measured elapsed time with overhead included. For separate protocol planning, multiply predictions by 1.15 and divide by the slowest 384-update training rate of 69,311.68. Do not combine the two adjustments. The required training-only rates are 8,040 and 32,157 targets/s rounded up. Using even the slower C-only 128-update rate throughout gives 5.63 and 22.52 hours with the allowance. These extrapolations assume comparable validation size, checkpoint cadence and sustained device availability. Recheck them on expanded data.

Each row takes 2,049 × 2 bytes plus negligible array headers. Four rolling checkpoints and one temporary file at about 1.51 GB each, plus one 0.506 GB export, give a conservative working estimate of 8.57 and 11.76 GiB including packed arrays. Allow extra for longer histories, logs, the environment, retained pilots and preparation. Keep the 120 GiB working budget. The WSL volume had roughly 885 GiB free with the rehearsal on disk. A bounded preparation pass still needs a measured high-water mark for raw sources, exclusions, indexes and scratch.

### Electricity scenarios

Integrating GPU board watts with monotonic sample intervals yielded **0.236 kWh** for the two training processes. This includes other GPU activity and excludes the rest of the PC. No wall meter or tariff was supplied. The following example uses 500 W whole-PC draw and €0.30/kWh for illustration. Change both for a household estimate. Cost equals hours × average wall watts × tariff / 1,000.

| Run | GPU kWh | Example wall kWh | Example cost |
|---|---:|---:|---:|
| RTX 512 measured duration | 0.236 | 0.309 | €0.09 |
| RTX 4,096 at 5.57 h | 2.13 | 2.78 | €0.84 |
| RTX 16,384 at 22.27 h | 8.52 | 11.13 | €3.34 |

GPU projections use the 382.7 W sample mean. The Mac has no power trace. For example, an assumed 80 W at the wall over 5.93 h gives 0.475 kWh and €0.14 at the same tariff. These assumptions cannot establish an energy-efficiency ranking.

## Expanding the data

These are **minimum block gaps against the packed 512 inventory**, using the largest prefix needed across arms in each pool. They are planning differences. A changed family index, quarantine list or tokenizer requires a fresh pack and may invalidate that credit. The archive has no extra eligible JSONL from which to measure unused capacity.

| Pool | Available | 4,096 needed | Gap | 16,384 needed | Gap |
|---|---:|---:|---:|---:|---:|
| Wikipedia | 8,192 | 65,536 | 57,344 | 262,144 | 253,952 |
| Books | 8,192 | 65,536 | 57,344 | 262,144 | 253,952 |
| General Q&A | 7,168 | 57,344 | 50,176 | 229,376 | 222,208 |
| Lessons | 1,024 | 8,192 | 7,168 | 32,768 | 31,744 |
| Code | 4,096 | 32,768 | 28,672 | 131,072 | 126,976 |
| Math and science Q&A | 1,536 | 12,288 | 10,752 | 49,152 | 47,616 |
| Paper bodies | 3,072 | 24,576 | 21,504 | 98,304 | 95,232 |
| Abstracts | 1,536 | 12,288 | 10,752 | 49,152 | 47,616 |
| Total | 34,816 | 278,528 | 243,712 | 1,114,112 | 1,079,296 |

Each gap block requires 2,048 new target IDs. The short study lacks 499,122,176 targets and the long one lacks 2,210,398,208. Each book source must supply 32,768 or 131,072 blocks, each lesson source 4,096 or 16,384. At both lengths enforce the 20% site cap at **both** general Q&A endpoints, including B/C's shorter prefix. Expand beyond five reviewed sites and keep the math sites disjoint.

1. Extend the pinned Wikipedia, Stack Exchange, code, paper and abstract shards. Track revision families, attribution and rights per item. Audit additional book editions and course chapters before counting them. Books are especially constrained because the rehearsal already drew on all five DOAB files. Keep the two book sources balanced. Inspect shared passages across textbooks and courses, forked repositories and DOI aliases across paper bodies and abstracts.
2. Replace the packer's in-memory lists and 13-word tuple set with a bounded streaming pass, disk-backed family and span indexes, and an external deterministic shuffle. Close transitive aliases before assigning splits. Freeze the index and exclusions as a new version. Quarantine overlap with reserved material before either BPE fit. Never recycle exhausted streams.
3. Add a dry-run inventory by source, family and site after screening, and count **distinct complete** target blocks under the selected BPE. Report per-prefix cap violations, duplicate skips, dropped tails and shortages together. Persist a private row-to-family/source map for auditing. Test skewed sites, depleted pairs, duplicates across shard boundaries and interrupted packing.
4. Repeat the 64 MiB training-only BPE decision on the expanded snapshot per protocol. Recompute inventory and costs for the selected vocabulary. Freeze the manifest, tokenizer, shard order, checkpoint configuration and evaluation plan. Use a fresh pilot on those shards before authorizing a study. Test deterministic recovery at shard boundaries and measure peak disk and RAM throughout.

## Reproduce the rehearsal

Use the [setup, checksums and WSL library instructions](rtx-4090.md) before this Bash session. Use private fresh directories. The commands below assume the verified 512-step manifest and the locked environment. The full run used two trainer processes with a separate comparison against the baseline checkpoint in between. The optional GQA choice must also be passed on resume and export.

```bash
umask 077
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
set -euo pipefail
uv sync --locked
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
sha256sum --check SHA256SUMS
data=generated/rehearsal/data
cmp "$data/manifest.json" results/rehearsal-data.json
(cd "$data" && sha256sum --check ../SHA256SUMS)
for m in 1 2 4; do
    run=generated/4090-m$m
    uv run --locked python train_mix.py "$data" "$run" --device cuda --micro "$m" --until 25 | tee "$run.log"
done
# Only with measured headroom
uv run --locked python train_mix.py "$data" generated/4090-m8 --device cuda --micro 8 --until 25 | tee generated/4090-m8.log
```

Open `tmux -L pretrain new-session -s rtx512` in the checkout. Repeat the WSL library exports there if needed. In a separate pane, sample device telemetry with the command below and stop it after training. Use the same ID as the trainer.

```bash
/usr/lib/wsl/lib/nvidia-smi -i 0 --query-gpu=timestamp,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.free --format=csv,nounits -l 1
```

In the training pane run the following. Inspect the first log and require replay success before continuing. After an interruption use the resume command with the last complete checkpoint and a fresh log filename.

```bash
umask 077
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
data=generated/rehearsal/data
run=generated/rtx512
cmp "$data/manifest.json" results/rehearsal-data.json
train=(uv run --locked python train_mix.py "$data" "$run" --device cuda --micro 4 --native-gqa)
"${train[@]}" --until 25 | tee "$run.log"
grep -q '"replay_ok": true' "$run.log"
"${train[@]}" --resume | tee "$run-resume.log"
uv run --locked python verify_mix.py "$data" "$run"
"${train[@]}" --export C
uv run --locked --offline python check_export.py "$data" "$run"
```

For the independent fused pilot only, set `fused=True` in the two AdamW parameter groups before any optimizer step in a disposable checkout, keep `foreach=False`, omit `--native-gqa` and use a separate output directory. Discard that experimental code before any comparison. The production trainer keeps the original optimizer.
