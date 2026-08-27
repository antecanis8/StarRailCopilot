# OCR Benchmark: PP-OCRv3 vs PP-OCRv6

评估把 SRC 的 PP-OCRv3 (pponnxcr) 换成 PP-OCRv6 (rapidocr) 的收益，
以及 A 类特殊处理（错字纠错）能否去掉。仅 CN 服。

## 1. 采集测试集

用环境变量启动 SRC，正常运行/挂机即可全量采集（含失败样本）：

```
set SRC_OCR_COLLECT=./screenshots/ocr_dataset
python gui.py
```

- 产出 `index.jsonl`（标注索引）+ `images/`（pre_process 之前的原始 crop）。
- 匹配成功的自动带标签；Digit/DigitCounter 无标签样本先囤，按需人工标注。
- 去重：同按钮同图只存一次，每按钮上限 10 张（`OcrCollector.MAX_PER_BUTTON`）。
- 多跑模拟宇宙/忘却之庭等场景，目标 1000+ 条。

## 2. 速度摸底（不依赖采集）

```
python dev_tools/ocr_bench/speed_test.py --dataset ./screenshots/ocr_dataset --tiers tiny,small,medium
```

淘汰规则：单次 detect+rec 平均耗时 > v3 的 2 倍即淘汰该档位。

## 3. 回放评测

```
python dev_tools/ocr_bench/replay.py --dataset ./screenshots/ocr_dataset --tiers tiny,small
python dev_tools/ocr_bench/report.py --results ./screenshots/ocr_dataset/results.json
```

矩阵：{v3, v6 各档} × {裸(AB 关), B 开, AB 开}。基线自检：`v3_AB_current`
必须 100% 复现采集时标签，否则先修 bug 再看数字。

## 判定标准（看结果前定死，勿改）

- 主判据：总命中率 最佳 v6+B 档 ≥ `v3_AB_current`
- 护栏：n≥30 的任务区域退化 >2pp → 列入人工审查（不自动否决）
- 副判据：裸 v6 > 裸 v3；v6+B ≈ v6+AB → A 类可去

## 依赖说明

rapidocr==3.9.2 自带 Det/Rec PP-OCRv6 small ONNX；tiny/medium 首次运行自动下载。
v6 模型 IR version 10 需要 onnxruntime>=1.17（本 venv 已升到 1.18.1，
pponnxcr v3 模型在新版 ORT 下验证可正常加载）。

## A/B/C 分类

见 `module/ocr/flags.py` 文档与各处 `# Bucket A/B` 注释。
A = 模型纠错（关掉测 v6 裸实力）；B = UI/图像补偿；C = 纯解析（恒开）。
生产环境两开关恒为开，行为与改造前逐字节一致。
