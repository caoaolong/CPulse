# @cpulse/profile-viz

可视化 CPulse `--verbose` 生成的 JSONL（默认在仓库根目录 `profiles/`）。

```bash
cd tools/profile-viz
npm start
```

浏览器打开 http://127.0.0.1:5177

- 左侧列出 `profiles/*-verbose.jsonl`，勾选加入对比（最多 6 个）
- 可指定一个「基准」；点文件名或统计卡切换「焦点」
- 也可本地多选上传 jsonl
- 图表：多色 token 曲线、stage 分组柱（含相对基准 Δ）、绝对热力 + Δ 热力
