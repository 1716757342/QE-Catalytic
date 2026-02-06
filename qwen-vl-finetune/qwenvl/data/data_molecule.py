# qwen-vl-finetune/qwenvl/data/data_molecule.py

import json
import torch
from torch.utils.data import Dataset
from dataclasses import dataclass
import transformers
from typing import Dict, Sequence

# Import required helpers and constants from data_qwen.py
from .data_qwen import preprocess_qwen_2_visual, IGNORE_INDEX, IMAGE_TOKEN_INDEX

class LazyMoleculeDataset(Dataset):
    """
    Dataset that loads both 3D molecule data and text-only data.
    It checks whether each sample contains a "molecule" field.
    """
    def __init__(self, json_path: str, tokenizer: transformers.PreTrainedTokenizer):
        super(LazyMoleculeDataset, self).__init__()
        self.tokenizer = tokenizer
      
        with open(json_path, 'r') as f:
            self.annotations = json.load(f)
      
        # Count samples by modality
        # Require both molecule field and <image> placeholders
        molecule_samples = 0
        for ann in self.annotations:
            has_molecule = "molecule" in ann and ann["molecule"]
            has_image = any(
                "<image>" in conv.get("value", "")
                for conv in ann.get("conversations", [])
            )
            if has_molecule and has_image:
                molecule_samples += 1
        
        text_samples = len(self.annotations) - molecule_samples
        print(
            f"Loaded {len(self.annotations)} samples: {molecule_samples} multimodal, "
            f"{text_samples} text-only."
        )

    def __len__(self):
        return len(self.annotations)

    @property
    def modality_lengths(self):
        """
        Return modality lengths for smart sampling.
        Based on Qwen-VL:
        - Multimodal samples (<image>): positive length (token count + atom estimate)
        - Text-only samples: negative length (-token count)
        This groups samples of similar modality in the same batch.
        """
        length_list = []
        for sample in self.annotations:
            conversations = sample.get("conversations", [])
            # Estimate token count by whitespace split
            num_tokens = sum(
                len(conv.get("value", "").split()) 
                for conv in conversations
            )
            
            # Check for multimodal samples
            has_image = any(
                "<image>" in conv.get("value", "")
                for conv in conversations
            )
            
            if has_image and "molecule" in sample:
                # Multimodal: positive length = tokens + atom estimate
                num_atoms = len(sample["molecule"].get("z", []))
                # Each atom roughly equals a few tokens
                length_list.append(num_tokens + num_atoms * 2)
            else:
                # Text-only: negative length
                length_list.append(-num_tokens)
        
        return length_list

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        source_data = self.annotations[i]
        conversations = source_data["conversations"]

        # Check whether this is a valid molecule sample
        # Condition 1: sample has a non-empty "molecule" field
        has_molecule_data = "molecule" in source_data and source_data["molecule"]
        
        # Condition 2: conversations contain <image> placeholders
        # Check all rounds for "value" or "content"
        has_image_placeholder = any(
            "<image>" in (conv.get("value", "") or conv.get("content", ""))
            for conv in conversations
        )
        
        # Treat as molecule sample only if both conditions are met
        is_molecule_sample = has_molecule_data and has_image_placeholder

        if is_molecule_sample:
            molecule_data = source_data["molecule"]
            num_atoms = len(molecule_data["z"])

            # Insert placeholders for molecule samples
            data_dict = preprocess_qwen_2_visual(
                [conversations],
                self.tokenizer,
                grid_thw_image=[num_atoms],
            )

            item = {
                "input_ids": data_dict["input_ids"].squeeze(0),
                "labels": data_dict["labels"].squeeze(0),
                "atomic_numbers": torch.tensor(molecule_data["z"], dtype=torch.long),
                "coordinates": torch.tensor(molecule_data["pos"], dtype=torch.float32),
                "is_molecule": torch.tensor(True) # marker flag
            }
            
            # Add cell parameters if present
            if "cell" in molecule_data:
                item["cell"] = torch.tensor(molecule_data["cell"], dtype=torch.float32)

        else:
            # For text-only samples, do not insert placeholders
            # Note: text-only prompts should not contain <image>
            data_dict = preprocess_qwen_2_visual(
                [conversations],
                self.tokenizer,
                grid_thw_image=[], # empty list
            )
            item = {
                "input_ids": data_dict["input_ids"].squeeze(0),
                "labels": data_dict["labels"].squeeze(0),
                "is_molecule": torch.tensor(False) # marker flag
            }
        return item


@dataclass
class DataCollatorForMoleculeDataset(object):
    """
    Data collator for mixed molecule/text datasets.
    Handles text-only, molecule-only, and mixed batches.
    """
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        # 1) Pad text fields (common to all samples)
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        
        # 2) Determine max atom count from molecule samples
        # Ensure max_atoms is at least 1 to avoid zero-dim tensors
        max_atoms = max(
            (len(inst["atomic_numbers"]) for inst in instances if inst.get("is_molecule", False)),
            default=1
        )

        padded_atomic_numbers = []
        padded_coordinates = []
        molecule_mask = []
        
        # Cell tensors
        padded_cells = []

        # 3) Iterate samples and pad molecule data or create dummy data
        for instance in instances:
            if instance.get("is_molecule", False):
                # Pad molecule samples normally
                num_atoms = len(instance["atomic_numbers"])
                pad_len = max_atoms - num_atoms
                
                padded_z = torch.cat([instance["atomic_numbers"], torch.zeros(pad_len, dtype=torch.long)])
                padded_pos = torch.cat([instance["coordinates"], torch.zeros(pad_len, 3, dtype=torch.float32)])
                mask = torch.cat([torch.ones(num_atoms, dtype=torch.bool), torch.zeros(pad_len, dtype=torch.bool)])
                
                # If cell is present, use it; otherwise use zeros
                if "cell" in instance:
                    cell_tensor = instance["cell"]
                else:
                    cell_tensor = torch.zeros(6, dtype=torch.float32)
                padded_cells.append(cell_tensor)

            else:
                # Text-only samples: create dummy tensors matching max_atoms
                padded_z = torch.zeros(max_atoms, dtype=torch.long)
                padded_pos = torch.zeros(max_atoms, 3, dtype=torch.float32)
                mask = torch.zeros(max_atoms, dtype=torch.bool)
                
                # Text-only samples also need a dummy cell tensor
                padded_cells.append(torch.zeros(6, dtype=torch.float32))

            padded_atomic_numbers.append(padded_z)
            padded_coordinates.append(padded_pos)
            molecule_mask.append(mask)

        # 4) Consistency check (only if batch has molecule samples)
        has_molecule_in_batch = any(inst.get("is_molecule", False) for inst in instances)
        if has_molecule_in_batch:
            batch_image_tokens = (input_ids == IMAGE_TOKEN_INDEX).sum().item()
            batch_num_atoms = torch.stack(molecule_mask).sum().item()

            assert batch_image_tokens == batch_num_atoms, (
                f"Placeholder count ({batch_image_tokens}) does not match total atoms ({batch_num_atoms}). "
                "Check data and preprocessing logic."
            )

        # 5) Assemble final batch
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
            atomic_numbers=torch.stack(padded_atomic_numbers),
            coordinates=torch.stack(padded_coordinates),
            molecule_mask=torch.stack(molecule_mask),
            cell=torch.stack(padded_cells)
        )
        return batch

def make_supervised_molecule_data_module(tokenizer: transformers.PreTrainedTokenizer, data_args) -> Dict:
    """Factory for molecule datasets (supports mixed data)."""
    train_dataset = LazyMoleculeDataset(json_path=data_args.dataset_use, tokenizer=tokenizer)
    data_collator = DataCollatorForMoleculeDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)