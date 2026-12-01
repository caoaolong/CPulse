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
| 4 | 2026-12-01 | tiled GEMV | `gemv_bf16_tiled` / `tiled2`：block 协作把 `x` tile 进 shared；成对读 BF16 权重；用于 `gate_up`/`down`/`lm_head`/`o_proj` | 降 `x` 全局读放大，打大头 matvec | 对比 `175303`→`20261201-091240`：warm mean **1708→430**；Σ gate_up 1081→289；Σ down 325→31；lm_head 250→91 | **显著有效** |
| 5 | 2026-12-01 | warp GEMV for gate_up | `gemv_bf16_warp2`：一 warp 一行 + shuffle | 再打 Σ gate_up | vs `091240`：`092740` mean 433→878；**Σ gate_up 289→93（单项更快）**；但 Σ down 31→458、lm_head 91→186（代码未改这两处）。末 token 总耗时已接近。已回退 gate_up 到 tiled | 单项有效；整次对比不可用，暂回退 |
| 6 | 2026-12-01 | 运行时量化配置 | `--quant=none\|int8\|int4`；matmul 按行 scale；GPU tiled i8/i4 GEMV；embed/norm/bias 仍 BF16 | 降权重带宽 | int8 实测更慢（lm_head 暴涨）；BF16 默认保持 none | 配置可用；当前核不加速 |
| 7 | 2026-12-01 | warp GEMV 整包 | BF16：`o_proj`/`gate_up`/`down`/`lm_head` 全部 `gemv_bf16_warp(+2)` | 合并访存打大头 | vs tiled `091240`：`102936` warm mean **430→359**；Σ gate_up 289→111；但 **Σ qkv ~114 仍是旧 matvec** | 有效；qkv 未覆盖 |
| 8 | 2026-12-01 | warp qkv | `gemv_bf16_warp_qkv`：一 warp 一行，q/k/v 共享 x + bias 融合 | 打 Σ qkv（当时 ~32%） | vs `102936`：`105146` warm mean **359→171**；Σ qkv 114→5.4 | **显著有效**（注意时钟抖动） |
| 9 | 2026-12-01 | warp 访存再抠 | `gemv_bf16_warp(+2)`：shared-x tile + `__ldg` + uint2 打包读 W | 降 x 放大、加重合并；打 gate_up/down/lm_head | `141932-001` warm≈165（~6.1 tok/s）vs `105146`≈171；大头仍 gate_up/down/lm_head | **有效**（稳态接近/略优于 105146） |
| 10 | 2026-12-01 | MLP 轻融合 | `gemv_bf16_warp2_swiglu`：gate+up GEMV 写回时做 SwiGLU | 少 1 launch + 少写 g/u 中间缓冲 | （待测 vs `141932-001`；受时钟抖动干扰） | |
| 11 | 2026-12-01 | BF16 warp 再抠 | tile 256→512；`float4` 装 x；`uint2` 一次 4×BF16 | 再打 gate_up/down/lm_head | （待测 vs `141932-001`） | |

## 暂停

| 项 | 说明 |
|----|------|
| INT8/INT4 权重量化及 i8/i4 GEMV | **暂时抛弃全部量化方向**；`--quant` 代码可留，默认 `none`，近期不做加速投入 |

## 待做（按建议优先级 · 仅 BF16）

| 优先级 | 项 | 思路 | 备注 |
|--------|----|------|------|
| P0 | #11 实测 | warm vs `141932-001`；盯 Σ gate_up/down/lm_head | 同进程连续跑 |
| P1 | 填 #10 结论 | 融合本身 vs 时钟 | 可选 |
| P2 | MLP 再融 down | `gate_up+swiglu+down` 一段式 | #10 后再评估 |
| P1 | verbose 少 sync / 整步计时 | 测真实吞吐 | 测量通道 |
| P2 | rmsnorm + qkv 融合 | 减 launch | 占比已小，收益有限 |
| P3 | 多 token / batch | 提高 SM 占用 | 单请求 decode 吃不满 384 cores |
| P3 | Prefill 序列 matmul | 替代逐 token matvec | 见 `docs/total-plan.md` |
| P3 | Attention 专用核 | 长上下文更有意义 | 短 decode 不必优先 |

## 测量备忘

| Profile 文件 | 说明 |
|--------------|------|
| `20261130-164614-verbose.jsonl` | 合并 matvec 前附近 |
| `20261130-172552-verbose.jsonl` | matvec 合并后，较快一跑 |
| `20261130-174156-verbose.jsonl` | 并行 rmsnorm 后；首 token ~15s 冷启动，大 matvec 偏慢 |
| `20261130-175303-verbose.jsonl` | tiled GEMV 前（bias 融入后）warm≈1708 |
| `20261201-091240-verbose.jsonl` | tiled GEMV 后 warm≈430 |

新优化完成后：在「已完成」表加一行，并注明对比用的 jsonl 与 warm mean。
