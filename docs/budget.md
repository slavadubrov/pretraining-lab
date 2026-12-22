# Time one pretraining update and estimate a 48-hour run

The timing program trains on one fixed batch of generated integer IDs. It downloads no text or model weights, and uses no evaluation documents. Running it proves that the selected code and device can complete an update. A 15-minute synthetic rate cannot establish quality, sustained speed on a real corpus or the time to restore a training run.

## Reproduce the measurement

Use the repository root at tag `corpus`. The tiny CPU check needs no GPU. For a first GPU test choose one of the next two commands. Each runs one warmup, three timed updates and a temporary model and optimizer save. CUDA is unmeasured.

```bash
uv run --locked python pilot.py cpu
uv run --locked python pilot.py mps
uv run --locked python pilot.py cuda --micro 2
```

The longer Mac run uses the default microbatch of one. Record it in a **new file**, keeping the reference run intact.

```bash
uv run --locked python pilot.py mps --long > my-mps.jsonl
uv run --locked python budget.py > my-budget.csv
uv run --locked pytest -q tests/test_budget.py
```

The second command recomputes [the cost sheet](../results/budget.csv) from the **saved** [MPS run](../results/pilot-mps.jsonl). To use your own result, this example computes projections for one local device.

```bash
uv run --locked python - <<'PY'
from pathlib import Path
from budget import estimates, rate_from_log

rate = rate_from_log(Path("my-mps.jsonl"))
for row in estimates("my machine", rate, 1):
    print(row["study"], row["targets_each"], row["wall_h"])
PY
```

The supported hosts are macOS on Apple silicon and Linux on x86-64. Reserve 4 GiB free in the temporary directory. The long version times three intervals of at least five minutes each, capped at 256 updates per interval. A short run has a six-minute time limit, a long one 20 minutes. The limits are checked between updates. The program stops on new system swap-outs, elevated memory pressure on macOS, nonfinite gradient norms or nonfinite losses. An unrelated process can trigger a system-wide stop. MPS allocations are capped at 35% of the device's recommended working set. An accelerator may run out of memory even with this limit.

## What to compare

The [CPU run](../results/pilot-cpu.jsonl) uses two sequences of 128 positions, two 128-wide layers, 4 query heads, 2 key/value heads, 384 hidden units and 512 token IDs. This gives 459,392 parameters. Before timing, the program compares logits, the shared table gradient and the updated table on the same small batch against a CPU reference, with absolute tolerance 0.0001 and relative tolerance 0.0002. The CPU timing measures this small design only.

The [accelerator model](../pilot.py) has 125,854,464 trainable parameters. Each of 16 layers has width 768, 12 query and four key/value heads, head size 64, pre-RMSNorm, rotary positions, causal attention and a gated feed-forward network of width 2,048. Key and value heads are explicitly repeated for attention. The 32,768-row input table is also the output projection. All parameters use FP32. We use seed 42, AdamW with learning rate 0.0003, betas 0.9 and 0.95, epsilon 1e-8, matrix decay 0.1 and gradient norm clipping at 1. The timing probe uses a constant rate and repeats one batch. The [training comparison](../PROTOCOL.md) instead needs a schedule and fresh blocks.

Each accelerator update reads 64 rows of 2,049 IDs from host memory. The first 2,048 positions predict the last 2,048 IDs. The timer includes splitting and copying rows, scoring 131,072 targets, backpropagation, clipping, an optimizer step, memory sampling and device synchronization. It also includes the checks between consecutive updates in each interval. Initialization, the reference check, one warmup update and the final save are outside the timed intervals. There is no `torch.compile` or opt-in MPS CPU fallback.

The saved Mac run used macOS 27.2.1, Python 3.14.10 and PyTorch 2.15.0 on an M5 Max with 64 GiB of unified memory, AC power and Low Power Mode off. Other work ran on the machine. MPS values are the largest sampled [tensor](https://docs.pytorch.org/docs/2.15/generated/torch.mps.current_allocated_memory.html) and [Metal driver](https://docs.pytorch.org/docs/2.15/generated/torch.mps.driver_allocated_memory.html) byte counts observed so far, sampled after the forward calculation and after each update. They include overlapping allocations. They can miss a transient peak during backward. CUDA reports allocator maxima instead. The CPU has no GPU allocation measurement. Power draw, die temperature, thermal throttling and CUDA results remain unmeasured.

The last line records the elapsed time and size of writing weights and optimizer state, including flush and fsync, to a temporary file. The file is discarded. This is a timing probe, so it has no data cursors, random state or restart guarantee.

## Saved measurement

On December 23, 2026 the single warmup update took 19.95 s. The three timed intervals each completed 15 updates. Their rates were 6,145, 6,196 and 6,202 targets/s. Together they covered 5,898,240 targets in 954.27 s, or 6,181 targets/s. No new system swap-outs appeared. The measured rates showed no progressive slowdown. The largest sampled tensor and Metal driver allocations were 7.34 and 9.07 GiB. Writing 1,510,367,407 bytes took 0.51 s.

At the combined rate, the short and full A+B+C comparisons would take 62.43 and 249.72 hours with the 15% reserve. Neither fits 48 hours on this setup. The longest timed run used 45 measured updates, far fewer than a full training run.

## How to read the cost sheet

Sum the updates in the three timed intervals, multiply by 131,072 and divide by their combined elapsed seconds. Compare the individual rates to spot slowdowns. For one seed, A uses one endpoint's targets, A+C uses 1.25 times that many, and A+B+C uses 2.25 times as many because A and C share the first 75%. The sheet multiplies hours by 1.15 to allow for evaluation, saving and interruptions. Remove that allowance if those activities are already timed.

The 4090, four-card and H100 rows are hypothetical rates. The rental examples use [Runpod's Pod price list](https://www.runpod.io/pricing) on December 22, 2026. Blank prices mean unmeasured cost. No scenario includes storage, transfers, data preparation or failed pilots.

For the article's equal-work figure, fix the product of parameters and targets to `125854464 * 2147483648` and divide by the proposed parameter count. The weekend figure uses the two assumed single-4090 rates and the A+B+C rows. The microbatch figure computes `microbatch * 2048 * 32768 * 4` bytes for FP32 scores. The training timeline uses the [source quotas](../PROTOCOL.md).

Use the slowest sustained interval on **real** packed training data to decide what to start. For the full comparison with a 48-hour limit and 15% reserve, require at least 32,157 targets/s for 16,384 updates per endpoint or 8,040 for 4,096. Check available text, temporary space, peak memory, validation and restore before proceeding. No rate alone qualifies a run.
