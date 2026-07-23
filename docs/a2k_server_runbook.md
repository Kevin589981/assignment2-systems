# A2-K server runbook

This runbook leaves only GPU execution, official test capture, Profetto/plot screenshots,
and the public report to the human operator. Run commands serially in a fresh shell from
`/home/kevin/assignment2-systems-a2k`; do not stop unrelated WSL jobs.

## Environment

Use the existing CUDA 12.8 environment on the server. Do not install CUDA 13 wheels.
The Python interpreter must have PyTorch and Triton compatible with the server driver. The
scripts set the PyTorch allocator limit to 23552 MiB before creating a CUDA tensor.

```bash
export PY=/path/to/your/cuda128-venv/bin/python
export PYTHONPATH="$PWD:$PWD/cs336-basics:${PYTHONPATH:-}"
mkdir -p results
git rev-parse HEAD
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,power.limit,pstate --format=csv,noheader
```

The GPU must be a single RTX 4090 with at least 22 GiB free. If another process is using
the card, wait for it; do not lower the shapes or allocator limit.

## Code smoke tests

Run the CPU path first if the environment has no CUDA, then run the real CUDA tests. A GPU
skip is not a pass.

```bash
PYTHONDONTWRITEBYTECODE=1 "$PY" -m pytest tests/test_attention.py -v
```

Save the complete output, including the commit and GPU metadata, as
`results/unit_tests.txt`. Keep only the sanitized test output in the public submission.

## Formal matrices

Run each matrix in its own command. Each matrix driver starts one worker process per
configuration, so configurations do not share model state or compile caches.

```bash
mkdir -p results
"$PY" -m student_scripts.a2k.checkpoint_benchmark matrix \
  --device cuda --output results/checkpointing.csv \
  --metadata-output results/checkpointing_metadata.json

"$PY" -m student_scripts.a2k.attention_baseline matrix \
  --device cuda --output results/attention_baseline.csv \
  --metadata-output results/attention_baseline_metadata.json

"$PY" -m student_scripts.a2k.compile_comparison matrix \
  --device cuda --output results/compile_comparison.csv \
  --metadata-output results/compile_comparison_metadata.json

"$PY" -m student_scripts.a2k.correctness \
  --device cuda --output results/correctness.json \
  --metadata-output results/correctness_metadata.json

"$PY" -m student_scripts.a2k.flash_benchmark matrix \
  --device cuda --output results/flash_benchmark.csv \
  --metadata-output results/flash_benchmark_metadata.json

"$PY" -m student_scripts.a2k.finalize_results --results-dir results
"$PY" -m student_scripts.a2k.validate_results --results-dir results
"$PY" -m student_scripts.a2k.plot_results --results-dir results --output-dir assets
```

An OOM row is retained and is valid evidence. Do not delete it, silently change a shape,
or calculate speedup against a different shape/dtype/causal setting. If a worker fails for
an exception other than OOM, fix the code or environment and rerun that configuration.

## Public SummerQuest sync

The Windows SummerQuest repository expects the upstream worktree as a sibling named
`assignment2-systems`. When the WSL path is mapped into Windows as `Z:`, create the public
student directory in Windows once, then run the sync script from the SummerQuest root:

```bash
python3 scripts/create_assignment.py --name '<同学真名>' --assignment A2-K
python3 scripts/sync_a2k_submission.py --name '<同学真名>'
```

Copy only sanitized CSV/JSON/TXT result summaries and at least two cropped images into the
student A2-K directory. Never copy `.venv`, Triton/PyTorch caches, traces, memory pickles,
hostnames, usernames, UUIDs, or full terminal screenshots.

## Human-only deliverables

1. Run the real 4090 matrices and confirm `validate_results.py` passes.
2. Save `unit_tests.txt`, review metadata for public-safe fields, and create
   `memory_evidence.json` through `finalize_results.py`.
3. Review the two generated plots in `assets/`, crop or relabel them if necessary, and
   reference them in the personal A2-K `README.md`.
4. Write the theory/analysis sections: checkpoint asymptotics and block-size trade-off;
   explicit vs compiled attention; Triton tile/online-softmax/masking/precision design;
   correctness pass/fail/skip; speedups, OOM boundaries, and memory evidence.
5. Run `python3 scripts/validate_repo.py`, `git diff --check`, inspect the staged diff,
   and open the PR from the required `a2-k/<GitHub-ID>` branch.
