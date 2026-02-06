# /home/liyanjie/Qwen2.5_vl_EQU2/Qwen2.5-VL-main/qwen-vl-finetune/qwenvl/model/equiformer_wrapper.py

import torch
import torch.nn as nn
from typing import Optional, Tuple
from equiformer_pytorch import Equiformer

class EquiformerWrapper(nn.Module):
    """
    Wrapper that adapts Equiformer as the Qwen-VL vision module.
    """
    def __init__(self, equiformer_config: dict, qwen_vision_config):
        super().__init__()
        equiformer_config['dim'] = qwen_vision_config.hidden_size 
        print(f"Equiformer output dimension set to match Qwen's vision hidden size: {equiformer_config['dim']}")
        self.equiformer = Equiformer(**equiformer_config)
        self.config = qwen_vision_config
        self.merger = nn.Identity()

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        coordinates: torch.Tensor,
        molecule_mask: torch.Tensor,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Tuple[torch.FloatTensor]:
        """
        Forward pass.
        Normalize dtype and device for all input tensors here.
        """
        # 1) Get the current expected dtype (typically bfloat16) and device.
        #    This adapts to whatever state the model is in.
        target_dtype = next(self.parameters()).dtype
        target_device = next(self.parameters()).device

        # 2) Convert inputs before passing to Equiformer.
        #    atomic_numbers is long; only move device.
        atomic_numbers = atomic_numbers.to(device=target_device)
        #    coordinates must match target dtype.
        coordinates = coordinates.to(device=target_device, dtype=target_dtype)
        #    molecule_mask is bool; only move device.
        molecule_mask = molecule_mask.to(device=target_device)
        
        # 3) Inputs now match dtype/device; safe to run.
        molecule_features, _ = self.equiformer(
            inputs=atomic_numbers, 
            coors=coordinates, 
            mask=molecule_mask
        )
        
        return (molecule_features,)

    # --- Additional methods ---
    def print_trainable_parameters(self):
        """
        Print trainable parameter stats for compatibility with the training script.
        """
        print("--- Vision Module (Equiformer) ---")
        try:
            # Check whether the Equiformer module is trainable
            is_trainable = any(p.requires_grad for p in self.equiformer.parameters())
            
            if is_trainable:
                # Compute and print trainable parameter stats
                trainable_params = sum(p.numel() for p in self.equiformer.parameters() if p.requires_grad)
                total_params = sum(p.numel() for p in self.equiformer.parameters())
                print(f"  - Trainable: Yes")
                print(f"  - Trainable Parameters: {trainable_params} / {total_params} ({100 * trainable_params / total_params:.2f}%)")
            else:
                print(f"  - Trainable: No")

        except Exception as e:
            print(f"  - Could not determine trainable status: {e}")
        
        # Compatibility: original script checks merger, so print its status too
        merger_trainable = any(p.requires_grad for p in self.merger.parameters())
        print(f"  - Merger Module Trainable: {merger_trainable}")
        print("------------------------------------")