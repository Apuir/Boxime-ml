# Boxime 日常中文语言模型与端侧 NPU 训练管线

面向本地 GPU / CPU 与可选云端 Colab 的中文输入法下一词预测模型训练、静态语言模型构建与 ONNX / 高通 Hexagon v81 QNN 导出工具链。

本仓库是主工程 [Boxime](https://github.com/Apuir/Boxime) 的 `ml/` 子模块，也可独立使用。模型产物不进入 Git，请通过 Releases 发布；与主工程的兼容性由 `BXLM v1` 和 `ModelManifest` 契约约束。

## 1. 安装

需要 Python 3.10+，建议使用虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

支持 CPU、NVIDIA CUDA、Apple Silicon MPS 与 Intel XPU。默认 `--device auto` 会自动选择可用设备，也可以用 `--device` 显式指定。

## 2. 本地训练流程

### 2.1 准备语料

在线流式拉取（可选，不需要先下载完整数据集）：

```bash
python3 corpus/fetch_public_corpus.py \
  --output raw/ \
  --profile student-cs \
  --min-cjk-ratio 0.40
```

或完全离线：准备 `mix.json` 指向本地文件后执行：

```bash
python3 corpus/prepare_daily_corpus.py \
  --mix-config path/to/mix.json \
  --output data/daily \
  --segment
```

`mix.json` 格式示例：

```json
{
  "sources": [
    {"name": "dialogue", "weight": 0.60, "paths": ["raw/dialogue.jsonl.gz"]},
    {"name": "general",  "weight": 0.25, "paths": ["raw/wiki_news.txt.gz"]},
    {"name": "tech",     "weight": 0.15, "paths": ["raw/tech.txt.gz"]}
  ]
}
```

### 2.2 训练、续训与评测

```bash
python3 nwp/train.py \
  --data data/daily \
  --checkpoint checkpoints/boxime_25m.pt \
  --device auto --amp auto \
  --steps 30000 --batch-size 64 --lr 4e-4 \
  --qat W8A16 --qat-steps 4000 --save-every 1000
```

- `--device`：`auto`（默认）、`cpu`、`cuda`、`cuda:0`、`mps`、`xpu`
- `--amp`：`auto`（默认）、`off`、`bf16`、`fp16`；`auto` 在 CUDA/XPU 上自动选择合适精度，CPU/MPS 默认关闭
- CPU 本地调试可先用小步数：`--device cpu --amp off --steps 20 --batch-size 4`
- 断点续训加 `--resume`；评测执行：

```bash
python3 nwp/train.py \
  --data data/daily \
  --checkpoint checkpoints/boxime_25m.pt \
  --device auto --amp auto \
  --evaluate test
```

已有 checkpoint 格式保持兼容。

### 2.3 构建 KenLM 4-gram 与 `.bxlm`

需要自行安装 KenLM 并将 `lmplz` 放入 `PATH`；如果已有 `.arpa` 文件可跳过 `lmplz`：

```bash
lmplz -o 4 --prune 0 1 2 3 < data/daily/train.txt > data/daily/daily_4g.arpa
python3 lm/build_bxlm.py data/daily/daily_4g.arpa exports/boxime.bxlm
```

生成的 `.bxlm` 与主工程 `rust/crates/boxime-ranker/src/static_lm.rs` 的 `BXLM v1` 格式逐字节一致，可直接 mmap 加载。

### 2.4 导出模型

#### 通用 ONNX（无需高通工具链）

```bash
python3 nwp/export_onnx.py \
  --checkpoint checkpoints/boxime_25m.pt \
  --output exports/onnx
```

将生成静态 KV-cache 图 `boxime_s1.onnx`、`boxime_s32.onnx`，以及 `vocab.json`、`config.json`、`onnx_manifest.json`。可用 `--seqs 1,32` 自定义分桶（1–128）。需要普通 CPU INT8 量化时提供校准文本：

```bash
python3 nwp/export_onnx.py \
  --checkpoint checkpoints/boxime_25m.pt \
  --calibration data/daily/val.txt \
  --output exports/onnx-int8 \
  --int8
```

#### 高通 Hexagon v81 QNN（可选）

```bash
python3 nwp/export_qnn.py \
  --checkpoint checkpoints/boxime_25m.pt \
  --calibration data/daily/val.txt \
  --output exports/boxime_npu \
  --quantization W8A16
```

导出目录将生成 `htp_s1.onnx` / `htp_s32.onnx`（QNN 量化）、`cpu_s1.onnx` / `cpu_s32.onnx`（XNNPACK INT8 兜底）、`vocab.json`、`manifest.json`（与 `boxime-ai::ModelManifest` 逐字节对齐）以及 `compile_qairt.sh` / `compile_ort.sh`。生成 Hexagon v81 `EPContext` 二进制还需要 QAIRT 工具链或带 `QNNExecutionProvider` 的 ONNX Runtime，并执行：

```bash
python3 nwp/export_qnn.py --ep-context --output exports/boxime_npu
```

## 3. 语料配比建议

| 类别 | 建议占比 | 推荐开源语料示例 | 过滤原则 |
|---|---|---|---|
| 口语对话与日常表达 | **60%** | LCCC-large、NaturalConv、清洗后的社区日常问答 | 去重、去广告与刷屏重复、去除手机号/邮箱/身份证/URL 等 PII |
| 通用百科与新闻资讯 | **25%** | Wikipedia-zh、CLUECorpus 精选子集 | 过滤低汉字占比噪声行（默认 `min_cjk_ratio=0.45`） |
| 现代科技与职场书面语 | **15%** | 现代中文技术博客、通用书面文档 | 剔除古诗词堆砌与法律条文模板，避免污染日常打字候选 |

## 4. 可选：Google Colab

Colab 仅作为云端编排示例，调用的是同一套命令行脚本：

- 笔记本：`notebooks/boxime_colab_pro_train.ipynb`
- 将本仓库上传到 Google Drive 的 `MyDrive/Boxime/ml/`，按笔记本步骤执行即可

参考算力预算（Colab Pro 200 CU）：

| 阶段 | 建议实例 | 预计耗时 | 预计消耗 |
|---|---|---|---|
| 语料流式清洗、分词与去重 | Colab High-RAM CPU | 0.5–1.5 h | ~2–5 CU |
| KenLM 4-gram 训练 + `.bxlm` 编译 | Colab High-RAM CPU | 0.5–1 h | ~2–4 CU |
| BoximeLM-25M 预训练（2B–4B tokens）+ QAT 微调 | Colab A100 40GB | 4–8 h | ~50–90 CU |
| 静态分桶 ONNX 量化导出与离线评测 | Colab CPU / L4 | < 0.5 h | ~1–3 CU |

## 5. 本地单元测试

无需 GPU 或联网：

```bash
python3 -m unittest discover -s tests -v
```

## 6. 许可

本仓库原创代码以 Apache License 2.0 授权，全文见 [`LICENSE`](LICENSE)。第三方数据集、预训练模型与依赖包遵循各自许可；模型产物与训练语料不纳入本仓库的许可范围。
