# CPulse 推理性能优化记录

硬件默认：**GT 1030 (sm_61, 3 SM / 384 CUDA Cores, 64-bit 显存)**。  
测量：`--gpu --verbose` → `profiles/*-verbose.jsonl`，用 Profile Viz 对比。  
**建议：** 同一进程连续跑、丢掉前几个 token 再比 warm mean；GPU 时钟/占用不同会导致 matvec 整体漂移。

## 已完成

| # | 日期 | 项 | 改动要点 | 预期收益 | 实测（填 Profile 文件名 / mean / 关键 stage） | 结论 |
|---|------|----|----------|----------|-----------------------------------------------|------|
| 1 | 2026-11-30 | matvec 合并 | `matvec_bf16_2`（gate+up 共享 x）；`matvec_bf16_qkv`（q/k/v 共享 x） | 少 launch、少重复读 x；打 `gate_up`/`qkv` | 基准 `20261130-164614` mean≈3777；合并后 `20261130-172552` mean≈2170（Σ gate_up 2333→1485）。同日另一次 `174156` mean≈3740，大 matvec 回漂，疑环境/冷启动 | 有效；对比需 warm 稳态 |
| 2 | 2026-11-30 | 并行 rmsnorm | 单线程 → 256 线程 shared 归约；`attn_rms`/`mlp_rms`/`final_rms` | 去掉串行坑 | `172552`→`174156`：Σ attn_rms 13.4→6.5，Σ mlp_rms 7.3→5.6；总 mean 因 gate_up/down 变慢而变差（与本项无关） | rms 本身变快；总时间勿与冷跑混比 |
| 3 | 2026-11-30 | bias 融入 qkv | `matvec_bf16_qkv` 写回时加 q/k/v bias，去掉 3 次 `add_bf16_bias` | 少 3 次 launch / 中间写读 | （待测） | |

## 待做（按建议优先级）

| 优先级 | 项 | 思路 | 备注 |
|--------|----|------|------|
| P0 | 优化 / 替换 GEMV | tile、`x` 进 shared、向量化加载；或 cuBLAS GEMV | 最大头：`gate_up` / `down` / `lm_head` |
| P1 | MLP 融合 | `gate_up + swiglu + down` 一段式 | 减中间全局内存 |
| P1 | rmsnorm + qkv 融合 | 进一步减 launch | 在 bias 已融入 qkv 后更顺 |
| P2 | verbose 少 sync | 测吞吐时减少 per-stage `cudaDeviceSynchronize` | 不影响非 verbose 路径逻辑，但影响计时开销 |
| P2 | 权重量化 INT8/INT4 | 降带宽压力 | GT 1030 带宽墙明显时很香 |
| P3 | 多 token / batch | 提高 SM 占用 | 单请求 decode 吃不满 384 cores |
| P3 | Prefill 序列 matmul | 替代逐 token matvec | 见 `docs/total-plan.md` |
| P3 | Attention 专用核 | 长上下文更有意义 | 短 decode 优先不如 GEMV |

## 测量备忘

| Profile 文件 | 说明 |
|--------------|------|
| `20261130-164614-verbose.jsonl` | 合并 matvec 前附近 |
| `20261130-172552-verbose.jsonl` | matvec 合并后，较快一跑 |
| `20261130-174156-verbose.jsonl` | 并行 rmsnorm 后；首 token ~15s 冷启动，大 matvec 偏慢 |

新优化完成后：在「已完成」表加一行，并注明对比用的 jsonl 与 warm mean。
