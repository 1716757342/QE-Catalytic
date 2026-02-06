# QE-Catalytic
A Graph–Language Multimodal Base Model for Relaxed-Energy Prediction in Catalytic Adsorptio

# QE-Catalytic

面向催化吸附体系的图-语言多模态大模型，用于 relaxed-energy 预测与评估。

## 目录结构

- `Qwen/`：基础视觉语言模型（Qwen2.5-VL-3B、Qwen2.5-VL-7B）
- `pretrained_equiformer_v2/`：Equiformer-V2 预训练权重
- `checkpoints/`：训练得到的 QE-Catalytic-3B 与 QE-Catalytic-7B 权重

## 模型与权重（Hugging Face）

请将以下链接替换为实际 Hugging Face 地址（若已存在可直接使用）。

| 位置 | 说明 | Hugging Face 链接 |
| --- | --- | --- |
| `Qwen/` | Qwen2.5-VL-3B | https://huggingface.co/your-org/qwen2.5-vl-3b |
| `Qwen/` | Qwen2.5-VL-7B | https://huggingface.co/your-org/qwen2.5-vl-7b |
| `pretrained_equiformer_v2/` | Equiformer-V2 预训练权重 | https://huggingface.co/your-org/equiformer-v2-pretrained |
| `checkpoints/` | QE-Catalytic-3B | https://huggingface.co/your-org/qe-catalytic-3b |
| `checkpoints/` | QE-Catalytic-7B | https://huggingface.co/your-org/qe-catalytic-7b |

## 训练

使用脚本 `Q_fintune_turns.sh` 启动训练：

```bash
bash Q_fintune_turns.sh
```

## 测试

- 自动化测试：`CIL_final_model_evaluation_with_cell_support.py`
- 交互式测试：`CLI_many_turn_cell_single_adaptive.py`

示例：

```bash
python CIL_final_model_evaluation_with_cell_support.py
python CLI_many_turn_cell_single_adaptive.py
```

