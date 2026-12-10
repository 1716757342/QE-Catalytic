# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
import torch.nn as nn
import transformers
import json
from typing import Dict
from typing import Optional, List, Union, Tuple
import shutil
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import qwenvl.train.trainer
# from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)
from qwenvl.data.data_qwen import make_supervised_data_module
from qwenvl.data.data_qwen_packed import make_supervised_data_module_packed
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoTokenizer, AutoProcessor, Qwen2VLImageProcessor, Trainer
from qwenvl.model.equiformer_v2_wrapper import EquiformerV2Wrapper

# Data module for molecule / mixed molecule-text datasets
from qwenvl.data.data_molecule import make_supervised_molecule_data_module
# data_list resolves a registered dataset name to its file path
from qwenvl.data import data_list
from qwenvl.data.data_qwen import IMAGE_TOKEN_INDEX


from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLCausalLMOutputWithPast
from peft import LoraConfig, get_peft_model, PeftModel
# MMTG-Loss
from qwenvl.model.mmtg_loss import (
    MMTGLoss,
    EnergyRegressionHead,
    regression_positions_from_mask,
    gather_positions,
)


class Qwen2_5_VLForMolecule(Qwen2_5_VLForConditionalGeneration):
    # [MMTG] forward does not use num_items_in_batch. Declaring this makes the HF
    # Trainer scale the loss by gradient_accumulation_steps itself (otherwise the
    # scaling is skipped because forward accepts **kwargs).
    accepts_loss_kwargs = False

    def __init__(self, config):
        # 1. Build the base Qwen2.5-VL model
        super().__init__(config)

        # 2. MLP projector from the molecular encoder to the LLM hidden size.
        #    Every Qwen2_5_VLForMolecule instance owns its own projector.
        input_dim = self.config.vision_config.hidden_size  # e.g., 1280
        output_dim = self.config.hidden_size               # e.g., 2048

        self.molecule_projector = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim)
        )

        # [MMTG] numeric regression head h_reg: LLM hidden -> relaxed energy (normalised space)
        self.energy_head = EnergyRegressionHead(output_dim)
        # Default MMTG config; overridden from TrainingArguments in train()
        # (has no parameters, so it does not enter the state_dict)
        self.mmtg_loss_fn = MMTGLoss(lam=1.0, mode="mmtg")
        self._mmtg_stats = {}
        self._last_energy_pred = None

    def init_energy_head(self):
        """
        Explicitly initialise the regression head. from_pretrained's _init_weights
        does not guarantee LayerNorm initialisation, and parameters missing from a
        checkpoint may be uninitialised memory after meta-device loading. Under
        ZeRO-3 the parameters are gathered first.
        """
        import contextlib
        params = list(self.energy_head.parameters())
        ctx = contextlib.nullcontext()
        try:
            from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
            if is_deepspeed_zero3_enabled():
                import deepspeed
                ctx = deepspeed.zero.GatheredParameters(params, modifier_rank=0)
        except ImportError:
            pass
        with ctx, torch.no_grad():
            for m in self.energy_head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        input_ids: torch.LongTensor,
        # Molecule inputs
        atomic_numbers: Optional[torch.LongTensor] = None,
        coordinates: Optional[torch.Tensor] = None,
        molecule_mask: Optional[torch.BoolTensor] = None,
        # Periodic cell parameters
        cell: Optional[torch.Tensor] = None,
        # [MMTG] forward-prediction energy targets (B,) and answer-token mask (B, T)
        energy_target: Optional[torch.Tensor] = None,
        prop_token_mask: Optional[torch.BoolTensor] = None,
        # Standard arguments
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        # Accepted for compatibility but unused (original vision input)
        pixel_values: Optional[torch.Tensor] = None,
        **kwargs,  # accept any other arguments
    ) -> Union[Tuple, Qwen2_5_VLCausalLMOutputWithPast]:

        # ---- START: fusion logic mirroring the original Qwen-VL ----

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            # 1. Text embeddings
            inputs_embeds = self.model.embed_tokens(input_ids)

            # 2. Molecule features, if the batch contains molecule placeholders
            if atomic_numbers is not None and torch.sum(input_ids == IMAGE_TOKEN_INDEX) > 0:
                # 2.1 Encode with EquiformerV2 (cell is passed through) and project
                vision_outputs = self.visual(
                    atomic_numbers=atomic_numbers,
                    coordinates=coordinates,
                    molecule_mask=molecule_mask,
                    cell=cell,
                )
                molecule_embeds_raw = vision_outputs[0]
                molecule_embeds_projected = self.molecule_projector(molecule_embeds_raw)
                # 2.2 Source tensor for the scatter:
                # (batch_size, max_atoms, embed_dim) -> (total_atoms_in_batch, embed_dim),
                # keeping only real atoms (according to molecule_mask)
                source_features = molecule_embeds_projected[molecule_mask]

                # 2.3 Mask of all placeholder positions in input_ids
                image_mask = (input_ids == IMAGE_TOKEN_INDEX)

                # 2.4 Replace placeholder embeddings with atom features (masked_scatter).
                # The number of True entries equals the number of real atoms, which
                # the preprocessing guarantees (one placeholder per atom).
                image_mask_expanded = image_mask.unsqueeze(-1).expand_as(inputs_embeds)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask_expanded, source_features)

        # ---- END: fusion logic ----

        # 3. Run the LLM on the fused inputs_embeds
        outputs = self.model(
            input_ids=None,  # inputs_embeds is already built
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        # [MMTG] The regression head reads the hidden state of the last token before
        # the forward-prediction answer (the '\n' of the assistant header). Under
        # teacher forcing it never sees the energy digits of the answer, and it
        # matches the state at inference time before generation. It is always
        # computed when the batch carries prop_token_mask, so the head parameters
        # stay in the graph (DDP / ZeRO).
        energy_pred = None
        if prop_token_mask is not None:
            reg_pos = regression_positions_from_mask(prop_token_mask.to(hidden_states.device))
            energy_pred = self.energy_head(gather_positions(hidden_states, reg_pos))
        self._last_energy_pred = energy_pred.detach() if energy_pred is not None else None

        # [MMTG] Loss: forward-prediction turns -> L_MMTG(L_MAE, L_CE_prop);
        # other turns / tasks -> autoregressive CE.
        # With mode="ce" this is identical to the original token-averaged CrossEntropyLoss.
        loss = None
        if labels is not None:
            loss, stats = self.mmtg_loss_fn(
                logits,
                labels,
                energy_pred=energy_pred,
                energy_target=energy_target,
                prop_token_mask=prop_token_mask,
            )
            self._mmtg_stats = {k: v.detach() for k, v in stats.items()}

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen2_5_VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class MMTGTrainer(Trainer):
    """
    Adds MMTG statistics (prefix mmtg/) to the training logs:
      loss_ce_prop / loss_reg / mae_ev : averages weighted by n_prop (forward-prediction samples)
      loss_ce_other                     : CE of other tasks / turns (averaged over micro-batches
                                          that contain such tokens)
      n_prop                            : total forward-prediction samples in the logging window
                                          (summed over all ranks)
    Statistics are accumulated on the GPU (no per-step .item() sync) and
    all_reduced across ranks at each log call.
    """

    _KEYS = ("loss_ce_prop", "loss_reg", "mae_ev")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mmtg_core = None
        # [ce_prop*n, reg*n, mae*n, n_prop, ce_other_sum, ce_other_cnt]
        self._mmtg_acc = torch.zeros(6, dtype=torch.float64, device=self.args.device)

    def _find_core(self, model):
        if self._mmtg_core is None:
            for m in self.accelerator.unwrap_model(model).modules():
                if isinstance(m, Qwen2_5_VLForMolecule):
                    self._mmtg_core = m
                    break
        return self._mmtg_core

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        out = super().compute_loss(
            model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
        )
        if getattr(model, "training", False):
            core = self._find_core(model)
            st = getattr(core, "_mmtg_stats", None) if core is not None else None
            if st:
                dev = self._mmtg_acc.device
                zero = torch.zeros((), dtype=torch.float64, device=dev)
                n = st.get("n_prop", zero).to(dev, torch.float64)
                ce_o = st.get("loss_ce_other", zero).to(dev, torch.float64)
                upd = [st[k].to(dev, torch.float64) * n if k in st else zero for k in self._KEYS]
                upd += [n, ce_o, (ce_o > 0).to(torch.float64)]
                self._mmtg_acc += torch.stack(upd)
        return out

    def log(self, logs, start_time=None):
        # Aggregate only on training-step logs (reached by every rank), so the
        # all_reduce cannot deadlock.
        if "loss" in logs:
            self._mmtg_acc = self._mmtg_acc.to(self.args.device)
            acc = self._mmtg_acc.clone()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(acc)
            acc = acc.tolist()
            if acc[3] > 0:
                for j, k in enumerate(self._KEYS):
                    logs[f"mmtg/{k}"] = round(acc[j] / acc[3], 4)
            logs["mmtg/n_prop"] = acc[3]
            if acc[5] > 0:
                logs["mmtg/loss_ce_other"] = round(acc[4] / acc[5], 4)
            self._mmtg_acc.zero_()
        super().log(logs, start_time=start_time)


local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False
    # tune_mm_mlp controls the molecule projector (replaces the original ViT merger)
    if hasattr(model, 'molecule_projector'):
        if model_args.tune_mm_mlp:
            for n, p in model.molecule_projector.named_parameters():
                p.requires_grad = True
        else:
            for n, p in model.molecule_projector.named_parameters():
                p.requires_grad = False

    # [MMTG] the regression head is a new module and is always trained
    if hasattr(model, 'energy_head'):
        for n, p in model.energy_head.named_parameters():
            p.requires_grad = True

    # if model_args.tune_mm_mlp:
    #     for n, p in model.visual.merger.named_parameters():
    #         p.requires_grad = True
    # else:
    #     for n, p in model.visual.merger.named_parameters():
    #         p.requires_grad = False

    if model_args.tune_mm_llm:
        for n, p in model.model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
    else:
        for n, p in model.model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    # --- 1. Load the model ---
    # Determine the model type from its config file rather than from the path name
    from transformers import AutoConfig
    try:
        config = AutoConfig.from_pretrained(model_args.model_name_or_path)
        model_type = config.model_type
    except:
        # Fall back to the path name if the config cannot be read
        model_type = "qwen2_5_vl" if "qwen2.5" in model_args.model_name_or_path.lower() else "qwen2_vl"

    # Molecule datasets always use Qwen2_5_VLForMolecule, which supports both
    # multimodal (molecule) and text-only samples.
    if "MOLECULE_RELAXED_ENERGY" in data_args.dataset_use:
        if local_rank == 0:
            print("="*50)
            print("INFO: Molecule dataset detected. Loading Qwen2_5_VLForMolecule model class.")
            print("="*50)
        model, loading_info = Qwen2_5_VLForMolecule.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
            output_loading_info=True,
        )
        # [MMTG] explicitly initialise the head if the checkpoint has no weights for it
        # (first time MMTG is introduced)
        if any("energy_head" in k for k in loading_info.get("missing_keys", [])):
            rank0_print("[MMTG] No energy_head weights in checkpoint; re-initialising the regression head.")
            model.init_energy_head()
        model.mmtg_loss_fn = MMTGLoss(
            lam=training_args.mmtg_lambda,
            mode=training_args.mmtg_mode,
            linear_weight=training_args.mmtg_linear_weight,
            reg_loss_type=training_args.mmtg_reg_loss,
            energy_mean=training_args.energy_mean,
            energy_std=training_args.energy_std,
        )
        rank0_print(
            f"[MMTG] mode={training_args.mmtg_mode} lambda={training_args.mmtg_lambda} "
            f"reg={training_args.mmtg_reg_loss} energy_norm=({training_args.energy_mean}, {training_args.energy_std})"
        )
        data_args.image_processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
        ).image_processor
        data_args.model_type = "qwen2.5vl"
    elif model_type in ["qwen2_5_vl", "qwen2-5-vl"]:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.image_processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
        ).image_processor
        data_args.model_type = "qwen2.5vl"
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.image_processor = Qwen2VLImageProcessor.from_pretrained(
            model_args.model_name_or_path,
        )
        data_args.model_type = "qwen2vl"

    # --- 2. Model surgery: replace the Vision Transformer with EquiformerV2 ---
    if torch.distributed.get_rank() == 0:
        print("="*50)
        print("Model surgery: replacing the ViT with a pretrained EquiformerV2...")
    # Relative to the launch directory by default; override via environment variables.
    equiformer_v2_config_path = os.environ.get(
        "EQUIFORMER_V2_CONFIG", "./pretrained_equiformer_v2/equiformer_v2_N@8_L@4_M@2_31M.yml"
    )
    equiformer_v2_weights_path = os.environ.get(
        "EQUIFORMER_V2_WEIGHTS", "./pretrained_equiformer_v2/eq2_31M_ec4_allmd.pt"
    )
    original_vision_config = model.config.vision_config
    equiformer_v2_wrapper = EquiformerV2Wrapper(
        config_file=equiformer_v2_config_path,
        pretrained_path=equiformer_v2_weights_path,
        qwen_vision_config=original_vision_config
    )
    model.visual = equiformer_v2_wrapper
    target_dtype = torch.bfloat16 if training_args.bf16 else (torch.float16 if training_args.fp16 else model.dtype)
    target_device = training_args.device
    model.visual.to(device=target_device, dtype=target_dtype)
    if torch.distributed.get_rank() == 0:
        print("Model surgery done.")
        print("="*50)

    if data_args.data_flatten:
        print('4'*100)
        # replace_qwen2_vl_attention_class() # Assuming this is defined somewhere
    model.config.use_cache = False

    # --- 3. Configure trainable parameters (LoRA or full fine-tuning) ---
    if model_args.use_lora:
        rank0_print("INFO: LoRA is enabled. Preparing model for PEFT...")
        lora_config = LoraConfig(
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            target_modules=model_args.lora_target_modules,
            lora_dropout=model_args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            # [MMTG] the regression head is fully trained and saved with the adapter
            modules_to_save=["energy_head"],
        )
        set_model(model_args, model)
        model = get_peft_model(model, lora_config)
    else:
        rank0_print("INFO: LoRA is disabled. Using standard fine-tuning.")
        set_model(model_args, model)

    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    # Print the trainable-parameter status
    if torch.distributed.get_rank() == 0:
        print("="*50)
        print("--- Final Trainable Parameters Status ---")
        if model_args.use_lora:
            model.print_trainable_parameters()
        else:
            model.visual.print_trainable_parameters()
            model.model.print_trainable_parameters()
        print("="*50)

    # --- 4. Data loading ---
    if "MOLECULE_RELAXED_ENERGY" in data_args.dataset_use:
        if torch.distributed.get_rank() == 0:
            print("INFO: Detected molecule dataset. Using `make_supervised_molecule_data_module`.")
        dataset_name_key = data_args.dataset_use.split('%')[0]
        dataset_config = data_list([dataset_name_key])[0]
        data_args.dataset_use = dataset_config['annotation_path']
        data_module = make_supervised_molecule_data_module(tokenizer=tokenizer, data_args=data_args)
    elif data_args.data_packing:
        data_module = make_supervised_data_module_packed(tokenizer=tokenizer, data_args=data_args)
    else:
        data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)

    # --- 5. Trainer setup and training ---
    # [MMTG] Trainer with MMTG logging (the create_optimizer monkey patch still
    # applies through inheritance)
    trainer = MMTGTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()
    # Assuming data_args.image_processor is correctly defined
    if hasattr(data_args, 'image_processor'):
        data_args.image_processor.save_pretrained(training_args.output_dir)

    model.config.use_cache = True
    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
