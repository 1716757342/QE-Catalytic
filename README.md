![](QE-Catalytic-git.png)

![Status](https://img.shields.io/badge/status-active-brightgreen)
![CI](https://img.shields.io/badge/CI-passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.10-blue)
![Platform](https://img.shields.io/badge/platform-linux-lightgrey)
![License](https://img.shields.io/badge/license-MIT-blue)

# QE-Catalytic

面向催化吸附体系的图-语言多模态大模型，用于 relaxed-energy 预测、评估与实验复现。

---

## 快速开始

```bash
conda create -n qwen_cp python=3.10 -y
conda activate qwen_cp
pip install -r requirements.txt
# 训练
bash Q_fintune_turns.sh
# 自动化评测
python CIL_final_model_evaluation_with_cell_support.py
# 交互式评测
python CLI_many_turn_cell_single_adaptive.py
```

---

## 目录与资源

### 项目结构

```text
QE-Catalytic/
├─ Qwen/                         # Qwen2.5-VL-3B / 7B 基座模型
├─ pretrained_equiformer_v2/     # Equiformer-V2 预训练权重
├─ checkpoints/                  # QE-Catalytic-3B / 7B 训练权重
├─ Q_fintune_turns.sh            # 训练启动脚本
├─ CIL_final_model_evaluation_with_cell_support.py  # 自动化评测
└─ CLI_many_turn_cell_single_adaptive.py            # 交互式评测
```

### 模型与权重（Hugging Face）

Due to ICML’s double-blind policy, we were unable to identify a reliable way to release our checkpoints and dataset without risking the disclosure of personal or identifying information. To avoid potential desk rejection of the manuscript, we therefore choose to make the checkpoints publicly available after acceptance. Thank you for your understanding.

| 位置 | 说明 | Hugging Face 链接 |
| --- | --- | --- |
| `Qwen/` | Qwen2.5-VL-3B | https://huggingface.co/Qwen/Qwen2.5-3B-Instruct |
| `Qwen/` | Qwen2.5-VL-7B | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct |
| `pretrained_equiformer_v2/` | Equiformer-V2 预训练权重 | ------|
| `checkpoints/` | QE-Catalytic-3B | ------ |
| `checkpoints/` | QE-Catalytic-7B | ------ |
| `dataset/` | OC20-340k | ------ |
| `dataset/` | OC20-24k | ------ |


---

## 环境与依赖

推荐使用 Python 3.10，并通过 `requirements.txt` 安装依赖：

```bash
conda create -n qwen_cp python=3.10 -y
conda activate qwen_cp
pip install -r requirements.txt
```

如已完成安装，后续仅需 `conda activate qwen_cp` 即可。

---

## 训练

训练入口脚本为 `Q_fintune_turns.sh`，默认以 4 卡 `torchrun` 启动 Qwen-VL 微调。

### 0. 环境准备（如已完成可跳过）

```bash
conda activate qwen_cp
```

### 1. 训练前准备

打开脚本并确认/修改关键配置：

| 变量 | 说明 |
| --- | --- |
| `MODEL_PATH` | 基础模型路径（Qwen2.5-VL checkpoint） |
| `OUTPUT_DIR` | 训练输出目录（log 与 checkpoint） |
| `CACHE_DIR` | 缓存目录 |
| `DATASETS` | 训练数据配置字符串 |
| `CUDA_VISIBLE_DEVICES` | 可见 GPU 列表 |
| `NPROC_PER_NODE` | 单机进程数（需与 GPU 数量一致） |
| `MASTER_ADDR` / `MASTER_PORT` | 主节点配置（单机可默认） |

### 2. 启动训练（单机多卡）

在仓库根目录执行：

```bash
bash Q_fintune_turns.sh
```

### 3. 常见调参（脚本末尾 `torchrun` 参数）

| 目标 | 参数 |
| --- | --- |
| 训练轮数 | `--num_train_epochs` |
| 学习率 | `--learning_rate` / `--mm_projector_lr` / `--vision_tower_lr` |
| batch 与累计 | `--per_device_train_batch_size` / `--gradient_accumulation_steps` |
| 保存频率 | `--save_steps` / `--save_total_limit` |
| 最大长度 | `--model_max_length` |
| deepspeed 配置 | `--deepspeed ./qwen-vl-finetune/scripts/zero2_debug.json` |

如遇 NCCL 通信问题，可尝试调整脚本中的 `NCCL_*` 环境变量。

---

## 测试

测试包含自动化评测与交互式评测两部分。运行前请确保权重与数据路径已正确配置。

### 1. 自动化测试

脚本：`CIL_final_model_evaluation_with_cell_support.py`

用途：批量评估模型性能，输出逐样本结果与统计指标。

```bash
python CIL_final_model_evaluation_with_cell_support.py
```

运行前请在脚本顶部确认以下配置（脚本内修改）：

- `FINETUNED_MODEL_PATH`：微调权重路径（`checkpoints/` 内的 3B/7B）
- `JSON_DATA_PATH`：测试集 JSON 路径
- `CSV_OUTPUT_PATH`：评测结果 CSV 输出路径
- `NUM_SAMPLES_TO_TEST`：抽样数量（`None` 表示全量评测）
- `OUTLIER_THRESHOLD`：异常值阈值（绝对误差超过该值计为 outlier）

输出说明：

- 控制台会打印 MAE/中位数/标准差等统计信息
- 逐样本结果写入 `CSV_OUTPUT_PATH`（含预测值、真实值、绝对误差、状态）

### 2. 交互式测试

脚本：`CLI_many_turn_cell_single_adaptive.py`

用途：命令行交互式多轮评测，适合快速验证单样本输出。

```bash
python CLI_many_turn_cell_single_adaptive.py
```

运行前请在脚本顶部确认以下配置（脚本内修改）：

- `FINETUNED_MODEL_PATH`：微调权重路径
- `JSON_DATA_PATH`：交互式测试集 JSON 路径
- `MAX_NEW_TOKENS`：最大生成长度
- `CUDA_VISIBLE_DEVICES`：指定使用的 GPU

交互流程：

1. 启动后输入样本 `id`（来自 JSON 数据中的 `id` 字段）
2. 脚本会自动判断样本是否包含 `molecule` 并构建 3D 输入
3. 开始多轮对话，模型输出将实时流式打印

内置指令：

- `:id <sample_id>`：切换样本并清空上下文
- `:info`：显示当前样本信息
- `:reset`：清空对话上下文
- `:multimodal`：强制多模态模式（会自动添加 `<image>` token，仅对含分子样本有效）
- `:textonly`：强制文本模式（不添加 `<image>` token）
- `:auto`：根据训练数据自动选择模式
- `exit` / `quit`：退出程序
