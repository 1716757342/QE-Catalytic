# File path: qwen-vl-finetune/qwenvl/model/equiformer_v2_wrapper.py

import torch
import torch.nn as nn
import yaml
from typing import Optional, Tuple
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np


# --- Dynamic path setup ---
try:
    project_root = Path(__file__).resolve().parents[3] 
    equiformer_v2_root = project_root / 'equiformer_v2_all'
    if not equiformer_v2_root.exists():
        raise FileNotFoundError(f"Directory not found: {equiformer_v2_root}")
    if str(equiformer_v2_root) not in sys.path:
        sys.path.insert(0, str(equiformer_v2_root))
        print(f"Added path: {equiformer_v2_root}")
    from nets.equiformer_v2.equiformer_v2_oc20 import EquiformerV2_OC20
    print("Imported EquiformerV2_OC20 module.")
except (ImportError, FileNotFoundError) as e:
    raise

class EquiformerV2Wrapper(nn.Module):
    def __init__(self, config_file: str, pretrained_path: str, qwen_vision_config):
        super().__init__()
        self.device = torch.device("cpu")

        # 1) Load config
        with open(config_file, 'r') as f:
            equiformer_v2_config = yaml.safe_load(f)
        model_args = equiformer_v2_config['model']
        model_args.pop('name', None)
        
        # 2) Instantiate model
        self.equiformer = EquiformerV2_OC20(
            num_atoms=1, bond_feat_dim=1, num_targets=1, **model_args
        )

        # 3) Load pretrained weights
        try:
            state_dict = torch.load(pretrained_path, map_location="cpu")
            model_state_dict = state_dict.get('state_dict', state_dict.get('model', state_dict))
            new_state_dict = {k.replace('module.', '', 1): v for k, v in model_state_dict.items()}
            self.equiformer.load_state_dict(new_state_dict, strict=False)
            print("Loaded EquiformerV2 pretrained weights.")
        except Exception as e:
            print(f"Failed to load pretrained weights: {e}. Using random init.")

        # 4) Create final projection layer
        self.final_projector = nn.Linear(self.equiformer.sphere_channels, qwen_vision_config.hidden_size)
        self.config = qwen_vision_config
        self.merger = nn.Identity()

    # Helper function to convert cell parameters
    @staticmethod
    def _get_cell_matrix(cell_params: torch.Tensor) -> torch.Tensor:
        """
        Convert [N, 6] cell params (a, b, c, alpha, beta, gamma) to [N, 3, 3] cell matrices.
        Convention follows OC20/ASE.
        """
        # angles are in degrees, convert to radians
        alpha, beta, gamma = torch.deg2rad(cell_params[:, 3:]).T

        cos_alpha, cos_beta, cos_gamma = torch.cos(alpha), torch.cos(beta), torch.cos(gamma)
        sin_gamma = torch.sin(gamma)

        # Volume calculation
        volume = (
            cell_params[:, 0] * cell_params[:, 1] * cell_params[:, 2] *
            torch.sqrt(
                1 - cos_alpha**2 - cos_beta**2 - cos_gamma**2 + 2 * cos_alpha * cos_beta * cos_gamma
            )
        )

        cell = torch.zeros((cell_params.shape[0], 3, 3), device=cell_params.device, dtype=cell_params.dtype)
        
        cell[:, 0, 0] = cell_params[:, 0]
        cell[:, 0, 1] = cell_params[:, 1] * cos_gamma
        cell[:, 0, 2] = cell_params[:, 2] * cos_beta

        cell[:, 1, 1] = cell_params[:, 1] * sin_gamma
        cell[:, 1, 2] = cell_params[:, 2] * (cos_alpha - cos_beta * cos_gamma) / sin_gamma

        cell[:, 2, 2] = volume / (cell_params[:, 0] * cell_params[:, 1] * sin_gamma)

        return cell.transpose(1, 2) # Transpose to get vectors as columns

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        # Handle device transfer
        new_device = None
        if 'device' in kwargs:
            new_device = kwargs['device']
        elif len(args) > 0 and isinstance(args[0], (torch.device, str)):
            new_device = torch.device(args[0])
        if new_device:
            self.device = new_device
        
        # Handle dtype conversion (important for BFloat16 training)
        # Ensure equiformer submodule is also converted
        if 'dtype' in kwargs or (len(args) > 0 and isinstance(args[0], torch.dtype)):
            dtype = kwargs.get('dtype', args[0] if len(args) > 0 and isinstance(args[0], torch.dtype) else None)
            if dtype is not None:
                self.equiformer = self.equiformer.to(dtype=dtype)
                self.final_projector = self.final_projector.to(dtype=dtype)
        
        return self

    # Accept and use optional cell parameters in forward
    def forward(
        self,
        atomic_numbers: torch.LongTensor,
        coordinates: torch.Tensor,
        molecule_mask: torch.BoolTensor,
        cell: Optional[torch.Tensor] = None, # optional cell parameters
        **kwargs
    ) -> Tuple[torch.FloatTensor]:
        
        # CRITICAL FIX for BFloat16 compatibility:
        # Ensure equiformer module and all inputs match dtype
        if hasattr(self, 'equiformer'):
            # Get the dtype from model parameters (set by DeepSpeed)
            try:
                model_dtype = next(self.equiformer.parameters()).dtype
            except StopIteration:
                model_dtype = torch.float32
            
            # Convert equiformer module if needed (handles parameters AND buffers)
            if not hasattr(self, '_equiformer_dtype') or self._equiformer_dtype != model_dtype:
                self.equiformer = self.equiformer.to(dtype=model_dtype)
                self.final_projector = self.final_projector.to(dtype=model_dtype)
                self._equiformer_dtype = model_dtype
            
            # Convert input coordinates to match model dtype
            if coordinates.dtype != model_dtype:
                coordinates = coordinates.to(dtype=model_dtype)
        
        batch_size = coordinates.shape[0]
        num_atoms_per_molecule = torch.sum(molecule_mask, dim=1)
        
        batch_tensor = torch.repeat_interleave(
            torch.arange(batch_size, device=self.device),
            num_atoms_per_molecule
        )
        
        mock_data_dict = {
            'pos': coordinates[molecule_mask],
            'atomic_numbers': atomic_numbers[molecule_mask],
            'batch': batch_tensor,
            'natoms': num_atoms_per_molecule
        }

        # If cell parameters are provided, compute cell matrices and add to mock_data.
        if cell is not None:
            # Check for non-zero cell parameters to decide whether to apply PBC.
            is_periodic = torch.any(cell > 0, dim=1)
            if torch.any(is_periodic):
                # Convert [B, 6] -> [B, 3, 3]
                cell_matrix = self._get_cell_matrix(cell) 
                
                # EquiformerV2_OC20 requires cell and pbc flags
                mock_data_dict['cell'] = cell_matrix
                # Assume periodic in all directions
                mock_data_dict['pbc'] = torch.tensor([True, True, True]).expand(batch_size, 3)

        mock_data = SimpleNamespace(**mock_data_dict)

        # 1. Execute forward pass with autocast enabled for BFloat16
        # This ensures all operations inside equiformer use the correct dtype
        if hasattr(self, '_equiformer_dtype') and self._equiformer_dtype == torch.bfloat16:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                outputs_dict = self.equiformer(mock_data)
        else:
            outputs_dict = self.equiformer(mock_data)

        # 2) Read embeddings from the outputs dict
        node_embedding = outputs_dict['embedding']

        # 3) Extract scalar features [N, D] from [N, 25, D]
        scalar_features = node_embedding[:, 0, :]
        
        # Ensure scalar_features dtype matches final_projector for BFloat16 compatibility
        if hasattr(self, '_equiformer_dtype'):
            scalar_features = scalar_features.to(dtype=self._equiformer_dtype)

        # 4) Project features
        projected_features = self.final_projector(scalar_features)
        
        # 5) Prepare output
        output_tensor = torch.zeros(
            batch_size, 
            coordinates.shape[1],
            projected_features.shape[-1],
            device=self.device, 
            dtype=projected_features.dtype
        )
        output_tensor[molecule_mask] = projected_features
        
        return (output_tensor,)
        
    def print_trainable_parameters(self):
        print("--- Vision Module (EquiformerV2) ---")
        try:
            is_trainable = any(p.requires_grad for p in self.equiformer.parameters())
            if is_trainable:
                trainable_params = sum(p.numel() for p in self.equiformer.parameters() if p.requires_grad)
                total_params = sum(p.numel() for p in self.equiformer.parameters())
                print(f" - Trainable: Yes")
                print(f" - Trainable Parameters: {trainable_params} / {total_params} ({100 * trainable_params / total_params:.2f}%)")
            else:
                print(f" - Trainable: No")
        except Exception as e:
            print(f" - Could not determine trainable status: {e}")