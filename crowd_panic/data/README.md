# 逃窜数据的本机放置说明

> 本文档由 Grok Bot 优化整理。

本目录在公开仓库中只保留来源清单和划分信息，**不包含**原始视频、切片和骨骼序列。

仓库中保留的文件：

- `manifest.csv`：采集来源记录
- `splits/`：train / val / test 划分
- `skipped_sources.md`：跳过或未使用的来源说明

若要在本机复现训练或重新抽骨骼，请按 `manifest.csv` 自行获取可合法使用的公开素材，并放到：

```text
crowd_panic/data/raw/     原始视频（Pexels、Figshare、UMN、本机走廊片段等）
crowd_panic/data/clips/   由 prepare_clips.py 切出的训练 / 验证 / 测试片段
crowd_panic/data/skeletons/  由 extract_skeletons.py 抽出的骨骼序列
```

这些目录体积可超过 2 GB，且包含第三方视频，因此不进入本仓库。处理脚本见上级目录的 `collect_data.py`、`prepare_clips.py` 和 `extract_skeletons.py`。
