# A2-K：单卡显存优化与 GPU Kernels

> 这是个人 A2-K 提交 README 的报告草稿。复制到 SummerQuest 个人目录后，补齐表格中从
> \`results/*.csv\` 和 \`results/*.json\` 读取的精确数值，并加入飞书补充文档链接。本文不包含
> 内部主机名、用户名、路径、UUID、进程信息或凭据。

## 基本信息

- 题面版本：\`26.1.4-k-rc.3\`
- starter commit：\`ca8bc81a59b70516f7ebb2da4808daade877c736\`
- 完成范围：Activation Checkpointing、显式 PyTorch attention、\`torch.compile\` 对照、纯 PyTorch tiled FlashAttention-2、学生 Triton forward、重计算式 backward、扩展 correctness 和 Flash 性能矩阵。
- 未完成项：optional Triton backward 和后续分布式训练内容不属于本 A2-K 提交。
- 代码提交 HEAD：以最终同步到 SummerQuest 的上游分支 commit 为准；本地实现提交包括 \`63b86f0\` 及其后续 correctness/benchmark 收尾修复。

## 环境与测量协议

正式结果来自单张 NVIDIA GeForce RTX 4090。开跑前 \`nvidia-smi\` 报告如下：

| 项目 | 值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090 |
| \`memory.total\` | 49140 MiB（该服务器报告的物理显存；实验使用 23 GiB allocator budget） |
| \`memory.free\` at start | 48518 MiB |
| Driver | 570.124.06 |
| Power limit | 450.00 W，默认设置 |
| P-state | P8 |
| PyTorch | 2.11.0+cu128 |
| CUDA build | 12.8 |
| Triton | 3.6.0 |
| TF32 | disabled for formal measurements and correctness reference |
| Allocator limit | 23552 MiB |
| Formal benchmark timer | \`triton.testing.do_bench\` for Flash matrix |
| Flash measurement | \`warmup=100\`、\`rep=300\`、\`quantiles=[0.2, 0.5, 0.8]\`，单位为 ms |

虽然该开发服务器向 \`nvidia-smi\` 报告了约 48 GiB 物理显存，所有正式进程都使用 23552 MiB
PyTorch allocator 上限，以保证结果不依赖大于题面 24 GiB 的可用预算。实际 allocator fraction
和峰值以 \`results/memory_evidence.json\` 为准。

## 1. Activation Checkpointing

### 理论

设 Transformer 有 \`N\` 个相同 block，每个 block 的边界 activation 大小为 \`A\`。不使用
checkpoint 时，反向需要保留所有 block 的 residual，峰值 activation memory 为
\`Theta(N A)\`，前向和反向计算量为 \`Theta(N)\` 倍单 block 计算量。

如果忽略计算代价，可以递归嵌套 checkpoint：最外层只保存输入/输出边界，反向进入某个
区间后再对子区间继续 checkpoint，直到单层。这样可以把同时 materialize 的 residual 数量
压到常数级，峰值 activation memory 为 \`Theta(A)\`；代价是递归重计算，最坏总计算量为
\`Theta(N log N)\`，具体常数取决于分割策略。

本实现的正式实验使用非嵌套 checkpoint，比较 block size \`1/2/4/8\`：

\`\`\`python
hidden = model.token_embeddings(tokens)
for start in range(0, len(model.layers), block_size):
    group = model.layers[start:start + block_size]

    def run_group(x, group=group):
        for layer in group:
            x = layer(x)
        return x

    hidden = checkpoint(run_group, hidden, use_reentrant=False)
logits = model.lm_head(model.ln_final(hidden))
\`\`\`

### 固定实验

脚本使用 Stanford medium 配置、24 层、batch size 1、BF16 autocast、FP32 参数和 AdamW。
1024 context 完成 baseline 与 block size \`1/2/4/8\`；2048 context 完成 baseline 和 1024
矩阵中 peak allocated 最低的 checkpoint 配置。结果文件为：

\`\`\`text
results/checkpointing.csv
\`\`\`

已确认的运行覆盖为：1024 的 5 个配置全部成功，2048 baseline 和自动选择的 block size 1
全部成功。最终 p50、peak allocated、peak reserved 和每步原始 samples 直接引用 CSV，不能
从终端输出重新估算。

### 分析

block size 越小，单个 checkpoint 区间内需要重建的 residual 越少，因此通常更省峰值显存；
但 checkpoint 边界数量增加，长期保存的边界 activation、函数调度和重计算次数也会增加。
block size 越大，边界开销减少，但一次反向重计算需要 materialize 更大的 block residual。
因此最佳 block size 由 residual 大小、边界 activation 数量、kernel 调度开销和 allocator
碎片共同决定，而不是只由 checkpoint 数量决定。

## 2. 显式 PyTorch Attention 与 \`torch.compile\`

### 显式基线

显式 baseline 按以下顺序实现：

1. \`S = QK^T / sqrt(d)\`；
2. 对 causal 配置应用上三角 mask；
3. 对最后一维执行 softmax；
4. 计算 \`O = PV\`。

实现没有调用 \`scaled_dot_product_attention\`、第三方 FlashAttention、xFormers 或其它 fused
attention API。固定矩阵为 batch size 1、BF16、causal，sequence length 为 \`512/2048/8192\`，
head dimension 为 \`64/128\`，分别记录 forward、backward 和 forward-backward。

结果文件：

\`\`\`text
results/attention_baseline.csv
\`\`\`

18 个配置行全部成功。CSV 中的 p20/p50/p80、peak allocated/reserved 和 measurement 设置
是报告中的唯一数字来源。

### Compile 对照

attention 对照覆盖：

- \`(sequence=512, head_dim=64)\`；
- \`(sequence=2048, head_dim=128)\`；
- \`(sequence=8192, head_dim=128)\`。

另外在 small model、batch size 1、context 512、BF16 上比较 eager/compiled 的 forward、
forward-backward 和完整 train step。每行单独记录 cold-start 和 steady-state latency。

\`torch.compile\` 的 cold-start 不能直接和 steady-state 比较：首次调用包括 graph capture、
shape specialization、Inductor/Triton code generation 和缓存建立；后续调用才反映稳定执行。
报告中的比较应同时讨论编译缓存、可能的 graph break 和固定 shape 对结果的影响。

结果文件：

\`\`\`text
results/compile_comparison.csv
\`\`\`

## 3. FlashAttention-2 Forward

### Pure PyTorch tiled reference

纯 PyTorch 实现对 query 和 key/value 两个维度分别分 tile。对每个 query tile，维护 FP32
的 running maximum \`m\`、running sum \`l\` 和 output accumulator。处理新的 key tile 时使用：

\`\`\`text
m_new = max(m_old, rowmax(S_tile))
l_new = exp(m_old - m_new) * l_old + rowsum(exp(S_tile - m_new))
O_new = exp(m_old - m_new) * O_old + exp(S_tile - m_new) @ V_tile
\`\`\`

最后输出 \`O = O_acc / l\`，并保存 \`L = m + log(l)\`。autograd context 保存 \`Q/K/V/O/L\`，
且只保存一个 query-shaped LSE tensor。

### Triton forward kernel

学生 Triton kernel 使用二维 launch grid：一个 program instance 负责一个 batch 中的一个
query tile，kernel 内部循环遍历所有 key/value tiles。online softmax 状态和 output
accumulator 均为 FP32；写回 output 时转换为输入 dtype。causal 模式通过 query/key index
比较生成 tile mask；无效 score 使用 \`-1e6\` 处理。

当前默认 tile 配置为：

| head dimension | query tile | key tile | warps | stages |
| ---: | ---: | ---: | ---: | ---: |
| 16/32/64 | 64 | 64 | 4 | 2 |
| 128 | 64 | 32 | 8 | 2 |

官方 CUDA tests 已经验证 PyTorch 和 Triton 两个 forward path 的 causal/non-causal 行为。

## 4. Backward 与正确性

### 重计算式 backward

backward 不保存完整的 attention probability matrix，而是用保存的 \`Q/K/V/O/L\` 和当前
\`dO\` 重计算：

\`\`\`text
D = rowsum(O ∘ dO)
P = exp(QK^T / sqrt(d) - L)
dV = P^T dO
dP = dO V^T
dS = P ∘ (dP - D)
dQ = dS K / sqrt(d)
dK = dS^T Q / sqrt(d)
\`\`\`

PyTorch 和 Triton autograd.Function 都调用同一套重计算式 backward；Triton forward 本身
仍然是学生自己实现的 \`@triton.jit\` kernel。optional Triton backward 不属于必做内容。

### 官方 GPU tests

\`results/unit_tests.txt\` 记录了：

\`\`\`text
6 passed in 22.07s
\`\`\`

测试覆盖 PyTorch/Triton forward 和 backward，causal/non-causal Triton cases 均实际执行，
没有 CUDA skip。

### 扩展 correctness

扩展矩阵覆盖：

- 3 个随机 seed：\`42/43/44\`；
- head dimension：\`32/64/128\`；
- dtype：FP32 和 BF16；
- causal/non-causal；
- output、LSE、\`dQ\`、\`dK\`、\`dV\`。

共生成 360 条 field-level 结果。最终 tolerance 为 FP32 \`1e-2\`、BF16 \`2e-2\`，并把相对
误差分母下限设为 \`1e-2\`，避免接近零的梯度元素产生没有解释意义的巨大 relative error。
结果校验已经通过：

\`\`\`text
valid A2-K result set: results
\`\`\`

精确最大绝对误差和最大相对误差应从最终的 \`results/correctness.json\` 填入，不从早期失败
诊断输出照抄。

## 5. 性能矩阵

Flash benchmark 使用同一张 RTX 4090、batch size 1、BF16、causal，比较：

- eager explicit PyTorch attention；
- compiled PyTorch attention；
- 学生 Triton FlashAttention-2。

核心矩阵包含 \`seq=512/2048/8192\`、\`head_dim=64/128\`、forward/backward/
forward-backward 三种 phase。16384 边界矩阵包含 \`head_dim=64/128\` 三种 phase，至少比较
eager 与 Triton。共生成 66 个 worker 结果，全部成功。

结果文件：

\`\`\`text
results/flash_benchmark.csv
\`\`\`

speedup 只在同 sequence、head dimension、dtype、causal、phase 且 eager 和对照实现都成功时
计算。p20/p50/p80、peak memory、speedup 和 Triton launch configuration 都应从 CSV 引用。

自动生成的图片：

![Checkpoint memory-compute trade-off](assets/checkpoint_tradeoff.png)

![FlashAttention latency matrix](assets/flash_latency.png)

## 6. 显存证据与公开性

正式结果汇总在：

\`\`\`text
results/memory_evidence.json
results/run_metadata.json
\`\`\`

\`memory_evidence.json\` 应包含实际 allocator fraction、23552 MiB allocator limit、24576 MiB
hard limit、所有正式进程的最高 peak allocated/reserved 和 \`within_24gib\`。本提交不包含完整
终端日志、编译缓存、trace、memory snapshot、pickle、模型权重、虚拟环境或内部路径。

结果与图片总大小约 1 MiB，低于 2 MiB 附件限制；最终同步后应再次运行 \`validate_repo.py\`。

## 7. 最小复现命令

\`\`\`bash
export PY="$PWD/.venv-cu128/bin/python"

PYTHONDONTWRITEBYTECODE=1 "$PY" -m pytest tests/test_attention.py -v

"$PY" -m student_scripts.a2k.validate_results \
  --results-dir results

"$PY" -m student_scripts.a2k.plot_results \
  --results-dir results \
  --output-dir assets
\`\`\`

代码同步到 SummerQuest 后：

\`\`\`bash
python3 scripts/sync_a2k_submission.py --name '<姓名>'
python3 scripts/validate_repo.py
git diff --check
\`\`\`

## 飞书补充文档

- 链接：<填写组织内公开的飞书 Doc/Wiki 链接>

