![](QE-Catalytic-git.png)

![Status](https://img.shields.io/badge/status-active-brightgreen)
![CI](https://img.shields.io/badge/CI-passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.10-blue)
![Platform](https://img.shields.io/badge/platform-linux-lightgrey)
![License](https://img.shields.io/badge/license-MIT-blue)

# QE-Catalytic

Relaxed energy is a core physical descriptor of catalytic reactivity, and its prediction accuracy directly determines the reliability of machine-learning-driven catalyst screening. While $E(3)$-equivariant graph neural networks (GNNs) can effectively model three-dimensional atomic structures and achieve strong performance, language-model-based approaches offer human-readable representations and reduce reliance on explicit graphs, but remain limited in energy-prediction accuracy and discriminating multiple configurations within the same system, even with GAP-CatBERTa-style graph-assisted pretraining.
To address these limitations, we propose \textbf{QE-Catalytic}, a multimodal framework that tightly integrates a large language model (Qwen) with an $E(3)$-equivariant graph Transformer (Equiformer-V2) for relaxed adsorption-energy prediction and inverse design on complex catalytic surfaces. Across multiple benchmarks and evaluation metrics, QE-Catalytic consistently outperforms baseline models. 

---

## Quick Start

```bash
conda create -n qwen_cp python=3.10 -y
conda activate qwen_cp
pip install -r requirements.txt
// Training
bash Q_fintune_turns.sh
// Automated evaluation
python CIL_final_model_evaluation_with_cell_support.py
// Interactive evaluation
python CLI_many_turn_cell_single_adaptive.py
```

## Directory & Resources
### Project Structure

```text
QE-Catalytic/
├─ Qwen/                         # Qwen2.5-VL-3B / 7B base models
├─ pretrained_equiformer_v2/     # Equiformer-V2 pretrained weights
├─ checkpoints/                  # QE-Catalytic-3B / 7B training checkpoints
├─ Q_fintune_turns.sh            # Training launch script
├─ CIL_final_model_evaluation_with_cell_support.py  # Automated evaluation
└─ CLI_many_turn_cell_single_adaptive.py            # Interactive evaluation
```

### Models & Weights (Hugging Face)

Due to EMNLP2026’s double-blind policy, we were unable to identify a reliable way to release our checkpoints and dataset without risking the disclosure of personal or identifying information. To avoid potential desk rejection of the manuscript, we therefore choose to make the checkpoints publicly available after acceptance. Thank you for your understanding.

| Directory | Name | Hugging Face Link |
| --- | --- | --- |
| `Qwen/` | Qwen2.5-VL-3B | https://huggingface.co/Qwen/Qwen2.5-3B-Instruct |
| `Qwen/` | Qwen2.5-VL-7B | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct |
| `pretrained_equiformer_v2/` | Equiformer-V2 | https://huggingface.co/Yanjie-CN/Equiformer-v2|
| `checkpoints/` | QE-Catalytic-3B | ------ |
| `checkpoints/` | QE-Catalytic-7B | ------ |
| `dataset/` | CatalyticMLLM-OC20 | [------ ](https://huggingface.co/datasets/Yanjie-CN/CatalyticMLLM-OC20|



---

## Environment & Dependencies

Python 3.10 is recommended. Install dependencies via `requirements.txt`:  

```bash
conda create -n qwen_cp python=3.10 -y
conda activate qwen_cp
pip install -r requirements.txt
```

Once installed, you only need to run:
```bash
conda activate qwen_cp
```
---

## Training
The training entry script is `Q_fintune_turns.sh`, which by default launches Qwen-VL fine-tuning using 4 GPUs via `torchrun`.

### 0. Environment Setup (skip if already done)

```bash
conda activate qwen_cp
```

### 1. Pre-training Configuration

| Variable                      | Description                                                 |
| ----------------------------- | ----------------------------------------------------------- |
| `MODEL_PATH`                  | Base model path (Qwen2.5-VL checkpoint)                     |
| `OUTPUT_DIR`                  | Training output directory (logs & checkpoints)              |
| `CACHE_DIR`                   | Cache directory                                             |
| `DATASETS`                    | Training dataset configuration string                       |
| `CUDA_VISIBLE_DEVICES`        | Visible GPU list                                            |
| `NPROC_PER_NODE`              | Number of processes per node (must match GPU count)         |
| `MASTER_ADDR` / `MASTER_PORT` | Master node configuration (default is fine for single-node) |


### 2. Launch Training

From the repository root:

```bash
bash Q_fintune_turns.sh
```

### 3. Common Hyperparameters (torchrun arguments at the end of the script)

| Goal                      | Parameter                                                         |
| ------------------------- | ----------------------------------------------------------------- |
| Number of epochs          | `--num_train_epochs`                                              |
| Learning rate             | `--learning_rate` / `--mm_projector_lr` / `--vision_tower_lr`     |
| Batch size & accumulation | `--per_device_train_batch_size` / `--gradient_accumulation_steps` |
| Save frequency            | `--save_steps` / `--save_total_limit`                             |
| Max sequence length       | `--model_max_length`                                              |
| Deepspeed config          | `--deepspeed ./qwen-vl-finetune/scripts/zero2_debug.json`         |


If NCCL communication issues occur, try adjusting NCCL_* environment variables in the script.
---

## Testing

Testing includes automated evaluation and interactive evaluation. Before running, ensure model weights and dataset paths are correctly configured.

### 1. Automated Evaluation

Script: `CIL_final_model_evaluation_with_cell_support.py`

Purpose: batch evaluation of model performance, producing per-sample results and aggregated metrics.

```bash
python CIL_final_model_evaluation_with_cell_support.py
```
Before running, confirm the following settings at the top of the script:

- `FINETUNED_MODEL_PATH`: fine-tuned checkpoint path (3B/7B under `checkpoints/`)
- `JSON_DATA_PATH`: test dataset JSON path
- `CSV_OUTPUT_PATH`: CSV output path for evaluation results
- `NUM_SAMPLES_TO_TEST`: number of samples to evaluate (`None` means full evaluation)
- `OUTLIER_THRESHOLD`: outlier threshold (absolute error above this value is counted as an outlier)

Output description:

- MAE / median / standard deviation and other statistics will be printed to the console
- Per-sample results are written to `CSV_OUTPUT_PATH` (including prediction, ground truth, absolute error, and status)

### 2. Interactive Evaluation

Script: `CLI_many_turn_cell_single_adaptive.py`

Purpose: command-line multi-turn interactive evaluation, suitable for quick inspection of individual samples.

```bash
python CLI_many_turn_cell_single_adaptive.py
```

Before running, confirm the following settings at the top of the script (edit inside the script):

- `FINETUNED_MODEL_PATH`: fine-tuned checkpoint path

- `JSON_DATA_PATH`: interactive test JSON path

- `MAX_NEW_TOKENS`: maximum generation length

- `CUDA_VISIBLE_DEVICES`: GPUs to use

Interaction workflow:

1. After startup, enter a sample `id` (from the `id` field in the JSON data)

2. The script automatically determines whether the sample contains a molecule and constructs 3D inputs

3. Multi-turn dialogue begins, with model outputs streamed in real time


Built-in commands:

- `:id <sample_id>:` switch sample and clear context

- `:info:` display current sample information

- `:reset:` clear dialogue context

- `:multimodal:` force multimodal mode (automatically adds <image> token; only valid for molecular samples)

- `:textonly:` force text-only mode (no <image> token)

- `:auto:` automatically select mode based on training data

- `exit/quit:` exit the program


