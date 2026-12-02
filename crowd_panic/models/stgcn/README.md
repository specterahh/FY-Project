# ST-GCN 权重说明

> 本文档由 Grok Bot 优化整理。

本目录存放自行训练的走 / 跑分类权重，单文件均小于 10 MB。

| 文件 | 版本 | 用途 |
|------|------|------|
| `stgcn_walk_run_v3.pt` | v3 | 当前默认推理权重（最佳轮次为第 12 个 epoch） |
| `stgcn_walk_run_v2.pt` | v2 | 中间结果，v3 从其继续微调 |
| `stgcn_walk_run_best.pt` | v1 | 对照用，推理默认不再使用，也不会被覆盖 |

冗余的 `*_last.pt` 未纳入仓库。训练过程、测试划分上的数字和必须披露的微调策略见 [../../README.md](../../README.md) 第 4.3 节。RTMO-m 的 ONNX 权重不在本目录，需在本机由 rtmlib 下载。
