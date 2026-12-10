import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    tune_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)
    # LoRA options
    use_lora: bool = field(
        default=False,
        metadata={"help": "Whether to use LoRA for fine-tuning."}
    )
    lora_r: int = field(
        default=64,
        metadata={"help": "LoRA attention dimension (rank)."}
    )
    lora_alpha: int = field(
        default=16,
        metadata={"help": "The alpha parameter for LoRA scaling."}
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "The dropout probability for LoRA layers."}
    )
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        metadata={"help": "The list of modules to apply LoRA to."}
    )

@dataclass
class DataArguments:
    dataset_use: str = field(default="")
    video_max_frames: Optional[int] = field(default=8)
    video_min_frames: Optional[int] = field(default=4)
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    base_interval: int = field(default=2)
    max_pixels: int = field(default=28 * 28 * 576)
    min_pixels: int = field(default=28 * 28 * 16)
    video_max_frame_pixels: int = field(default=32 * 28 * 28)
    video_min_frame_pixels: int = field(default=4 * 28 * 28)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None
    # Project-specific fields
    remove_unused_columns: bool = field(
        default=False,
        metadata={"help": "Whether to remove unused columns from the dataset. Set to False for custom data processing."},
    )
    # MMTG-Loss (QE-Catalytic, Sec. 3.4)
    mmtg_mode: str = field(
        default="mmtg",
        metadata={"help": "mmtg: forward property-prediction turns use MMTG-Loss; "
                          "linear: w * L_MAE + L_CE baseline; ce: autoregressive CE only (original behaviour)."},
    )
    mmtg_lambda: float = field(
        default=1.0,
        metadata={"help": "tanh gate coefficient lambda in MMTG, must be in (0, 1]."},
    )
    mmtg_linear_weight: float = field(
        default=1.0,
        metadata={"help": "Weight w of L_MAE in linear mode."},
    )
    mmtg_reg_loss: str = field(
        default="mae",
        metadata={"help": "Regression loss: mae (paper) | smooth_l1."},
    )
    energy_mean: float = field(
        default=0.0,
        metadata={"help": "Energy normalisation mean (eV); 0 computes the MAE directly in eV."},
    )
    energy_std: float = field(
        default=1.0,
        metadata={"help": "Energy normalisation standard deviation (eV); default 1."},
    )
