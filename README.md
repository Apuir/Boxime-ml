# Boxime 日常中文语言模型与端侧 NPU 训练管线

面向 **Google Colab Pro（200 算力单元）** 与 **高通骁龙 8 Elite Gen 5（SM8850 / Hexagon v81）** 设计的离线模型训练、静态语言模型构建与 QNN HTP 导出工具链。

本仓库是主工程 [Boxime](https://github.com/Apuir/Boxime) 的 `ml/` 子模块，也可独立使用。模型产物不进入 Git，请通过 Releases 发布；与主工程的兼容性由 `BXLM v1` 和 `ModelManifest` 契约约束。

## 1. 语料配比建议（日常中文输入优先）

| 类别 | 建议占比 | 推荐开源语料示例 | 过滤原则 |
|---|---|---|---|
| 口语对话与日常表达 | **60%** | LCCC-large、NaturalConv、清洗后的社区日常问答 | 去重、去广告与刷屏重复、去除手机号/邮箱/身份证/URL 等 PII |
| 通用百科与新闻资讯 | **25%** | Wikipedia-zh、CLUECorpus 精选子集 | 过滤低汉字占比噪声行（默认 `min_cjk_ratio=0.45`） |
| 现代科技与职场书面语 | **15%** | 现代中文技术博客、通用书面文档 | 剔除古诗词堆砌与法律条文模板，避免污染日常打字候选 |

## 2. Google Colab Pro（200 CU）算力预算估算

| 阶段 | 建议实例 | 预计耗时 | 预计消耗 |
|---|---|---|---|
| 语料流式清洗、分词与去重 | Colab High-RAM CPU | 0.5–1.5 h | ~2–5 CU |
| KenLM 4-gram 训练 + `.bxlm` 编译 | Colab High-RAM CPU | 0.5–1 h | ~2–4 CU |
| BoximeLM-25M 预训练（2B–4B tokens）+ QAT 微调 | Colab A100 40GB | 4–8 h | ~50–90 CU |
| 静态分桶 ONNX 量化导出与离线评测 | Colab CPU / L4 | < 0.5 h | ~1–3 CU |

整套流程约消耗 **55–100 CU**，剩余逾 100 CU 可用于语料消融与二次微调。

## 3. 命令行流程

### 步骤 0（可选）：在云端免鉴权流式拉取开源中文语料

```bash
python3 corpus/fetch_public_corpus.py \
  --output raw/ \
  --profile student-cs \
  --min-cjk-ratio 0.40
```

脚本直接从 Hugging Face 免鉴权流式拉取并按桶落盘为 `raw/{daily,general,modern}.txt`（支持断点跳过、简体过滤、段落长度归一化与兜底补齐），无需先下载原始语料到本地电脑。

### 步骤 A：流式清洗、按权重混配并切分语料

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

### 步骤 B：构建 KenLM 4-gram 并编译为 `.bxlm`

```bash
lmplz -o 4 --prune 0 1 2 3 < data/daily/train.txt > data/daily/daily_4g.arpa
python3 lm/build_bxlm.py data/daily/daily_4g.arpa exports/boxime.bxlm
```

生成的 `.bxlm` 与主工程 `rust/crates/boxime-ranker/src/static_lm.rs` 的 `BXLM v1` 格式逐字节一致，可直接 mmap 加载。

### 步骤 C：训练 BoximeLM-25M（支持断点续训与 W8A16/W8A8 QAT）

```bash
python3 nwp/train.py \
  --data data/daily \
  --checkpoint checkpoints/boxime_25m.pt \
  --steps 30000 --batch-size 64 --lr 4e-4 \
  --qat W8A16 --qat-steps 4000 --save-every 1000
```

Colab 断连后加 `--resume` 即可从 Google Drive 检查点无缝续训；评测执行：

```bash
python3 nwp/train.py \
  --data data/daily \
  --checkpoint checkpoints/boxime_25m.pt \
  --evaluate test
```

### 步骤 D：导出静态分桶 ONNX（`S=1` / `S=32`, `P_max=128`）与 Hexagon v81 QNN 清单

```bash
python3 nwp/export_qnn.py \
  --checkpoint checkpoints/boxime_25m.pt \
  --calibration data/daily/val.txt \
  --output exports/boxime_npu \
  --quantization W8A16
```

导出目录将生成 `htp_s1.onnx` / `htp_s32.onnx`（QNN 量化）、`cpu_s1.onnx` / `cpu_s32.onnx`（XNNPACK INT8 兜底）、`vocab.json`、`manifest.json`（与 `boxime-ai::ModelManifest` 逐字节对齐）以及 `compile_qairt.sh` / `compile_ort.sh`（用于在 QAIRT / ORT-QNN 环境下离线生成 Hexagon v81 `EPContext` 二进制）。

## 4. 一键 Colab Notebook 与本地单测

- Colab 笔记本：`notebooks/boxime_colab_pro_train.ipynb`
- 本地单元测试（无需 GPU/联网）：

```bash
python3 -m unittest discover -s tests -v
```
