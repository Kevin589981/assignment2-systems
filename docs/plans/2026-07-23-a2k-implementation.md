# A2-K Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Implement all A2-K code and server-side result generators while leaving only formal RTX 4090 execution, screenshot creation, and report writing to the user.

**Architecture:** A small reusable runtime layer enforces the 23 GiB contract and result schemas. Checkpointing, explicit attention, tiled PyTorch FlashAttention, Triton forward, and recomputation backward are implemented as independent components, then exercised by focused scripts.

**Tech Stack:** Python 3.12, PyTorch 2.11, Triton, pytest, CSV/JSON.

---

### Task 1: Clean A2-K package and runtime utilities

**Files:**
- Create: `cs336_systems/a2k/__init__.py`
- Create: `cs336_systems/a2k/runtime.py`
- Create: `student_scripts/a2k/__init__.py`
- Create: `student_scripts/a2k/common.py`

**Verification:** Import the package in the CPU environment, validate statistics and idempotent writers, and confirm allocator code does not initialize CUDA at import time.

### Task 2: Activation checkpointing implementation and benchmark

**Files:**
- Create: `cs336_systems/a2k/checkpointing.py`
- Create: `student_scripts/a2k/checkpoint_benchmark.py`

**Verification:** Compare checkpointed and baseline outputs/gradients on a small CPU model; inspect CLI help and dry-run configuration generation.

### Task 3: Explicit and tiled PyTorch attention

**Files:**
- Create: `cs336_systems/a2k/attention.py`
- Modify: `tests/adapters.py`

**Verification:** Run the official PyTorch forward/backward tests and additional causal/non-causal CPU checks for output, LSE, and gradients.

### Task 4: Student Triton forward and autograd integration

**Files:**
- Create: `cs336_systems/a2k/triton_attention.py`
- Modify: `tests/adapters.py`

**Verification:** Compile/import without Triton on CPU, run official tests with expected GPU skips, and statically inspect the kernel for one query tile per program, key/value loop, FP32 online-softmax state, and causal masking.

### Task 5: Attention baseline and compile benchmarks

**Files:**
- Create: `student_scripts/a2k/attention_baseline.py`
- Create: `student_scripts/a2k/compile_comparison.py`

**Verification:** Validate CLI matrices, OOM row preservation, quantile fields, peak-memory fields, and cold/steady compile separation.

### Task 6: Expanded correctness and Flash performance matrix

**Files:**
- Create: `student_scripts/a2k/correctness.py`
- Create: `student_scripts/a2k/flash_benchmark.py`

**Verification:** Run a CPU correctness smoke matrix for the PyTorch implementation and dry-run the exact required GPU matrices.

### Task 7: Result validation and server runbook

**Files:**
- Create: `student_scripts/a2k/validate_results.py`
- Create: `docs/a2k_server_runbook.md`

**Verification:** Validate fixture-shaped temporary results, run Ruff/compileall without bytecode output, and run the full CPU attention test suite.

### Task 8: Final branch audit

**Files:**
- Review all A2-K files and Git history.

**Verification:** Ensure no A2-P/A2-D files, caches, raw results, or environment files are tracked; verify frequent logical commits and produce the exact server commands that remain manual.

