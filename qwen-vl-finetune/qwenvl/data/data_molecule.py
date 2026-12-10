# /home/liyanjie/Qwen2.5_vl_EQU2/Qwen2.5-VL-main/qwen-vl-finetune/qwenvl/data/data_molecule.py

import json
import math
import torch
from torch.utils.data import Dataset, Sampler
from dataclasses import dataclass
import transformers
from typing import Dict, Sequence, Optional, List

# 确保可以从同级目录的 data_qwen.py 中导入所需函数和常量
from .data_qwen import preprocess_qwen_2_visual, IGNORE_INDEX, IMAGE_TOKEN_INDEX

# /home/liyanjie/Qwen2.5_vl_EQU2/Qwen2.5-VL-main/qwen-vl-finetune/qwenvl/data/data_molecule.p

# 确保可以从同级目录的 data_qwen.py 中导入所需函数和常量
class LazyMoleculeDataset(Dataset):
    """
    一个可以同时加载 3D 分子数据和纯文本数据的 Dataset。
    它会检查每个样本是否包含 "molecule" 字段。
    """
    def __init__(self, json_path: str, tokenizer: transformers.PreTrainedTokenizer):
        super(LazyMoleculeDataset, self).__init__()
        self.tokenizer = tokenizer
      
        with open(json_path, 'r') as f:
            self.annotations = json.load(f)
      
        self.multimodal_indices = []
        self.text_indices = []
        for i, ann in enumerate(self.annotations):
            has_molecule = "molecule" in ann and ann["molecule"]
            has_image = any(
                "<image>" in (conv.get("value", "") or conv.get("content", ""))
                for conv in ann.get("conversations", [])
            )
            if has_molecule and has_image:
                self.multimodal_indices.append(i)
            else:
                self.text_indices.append(i)

        print(f"成功加载 {len(self.annotations)} 个数据样本, 其中包含 {len(self.multimodal_indices)} 个多模态样本和 {len(self.text_indices)} 个纯文本样本。")

    def __len__(self):
        return len(self.annotations)

    @property
    def modality_lengths(self):
        """
        返回每个样本的模态长度，用于智能采样。
        参考Qwen-VL官方实现：
        - 多模态样本（包含<image>）：返回正数（token数 + 原子数估算）
        - 纯文本样本：返回负数（-token数）
        这样可以让相同模态的样本更容易被分配到同一batch
        """
        length_list = []
        for sample in self.annotations:
            conversations = sample.get("conversations", [])
            # 估算token数（简单计算：按空格分词）
            num_tokens = sum(
                len(conv.get("value", "").split()) 
                for conv in conversations
            )
            
            # 检查是否是多模态样本
            has_image = any(
                "<image>" in conv.get("value", "")
                for conv in conversations
            )
            
            if has_image and "molecule" in sample:
                # 多模态样本：正数 = token数 + 原子数估算
                num_atoms = len(sample["molecule"].get("z", []))
                # 每个原子约等于多个token的计算量
                length_list.append(num_tokens + num_atoms * 2)
            else:
                # 纯文本样本：负数
                length_list.append(-num_tokens)
        
        return length_list

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        source_data = self.annotations[i]
        conversations = source_data["conversations"]

        # 检查这是否是一个有效的分子样本
        # 条件1: 样本中包含 "molecule" 字段且不为空
        has_molecule_data = "molecule" in source_data and source_data["molecule"]
        
        # 条件2: 对话内容中必须包含 <image> 占位符
        # 检查所有对话轮次的 "value" 或 "content" 字段是否包含 <image>
        has_image_placeholder = any(
            "<image>" in (conv.get("value", "") or conv.get("content", ""))
            for conv in conversations
        )
        
        # 只有同时满足两个条件，才作为分子样本处理
        is_molecule_sample = has_molecule_data and has_image_placeholder

        if is_molecule_sample:
            molecule_data = source_data["molecule"]
            num_atoms = len(molecule_data["z"])

            # 为分子样本插入占位符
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
                "is_molecule": torch.tensor(True) # 添加一个标志位
            }
            
            # 【【【 新增代码块开始 】】】
            # 检查并添加 cell 参数
            if "cell" in molecule_data:
                item["cell"] = torch.tensor(molecule_data["cell"], dtype=torch.float32)
            # 【【【 新增代码块结束 】】】

        else:
            # 对于纯文本样本，不插入任何占位符
            # Note: 确保纯文本样本的 prompt (value) 中不应包含 <image> 字符串
            data_dict = preprocess_qwen_2_visual(
                [conversations],
                self.tokenizer,
                grid_thw_image=[], # 传入空列表
            )
            item = {
                "input_ids": data_dict["input_ids"].squeeze(0),
                "labels": data_dict["labels"].squeeze(0),
                "is_molecule": torch.tensor(False) # 添加一个标志位
            }
        return item


class ModalityGroupedDistributedSampler(Sampler):
    def __init__(self, dataset, batch_size: int, num_replicas: int, rank: int = 0, seed: int = 0, drop_last: bool = False, length_bucket_size: int = 1024):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.drop_last = drop_last
        self.length_bucket_size = max(1, length_bucket_size)
        self.epoch = 0
        self.global_batch_size = batch_size * num_replicas

        if not getattr(dataset, "multimodal_indices", None) and not getattr(dataset, "text_indices", None):
            raise ValueError("ModalityGroupedDistributedSampler requires dataset modality indices.")

        self.lengths = [abs(int(length)) for length in getattr(dataset, "modality_lengths", [1] * len(dataset))]
        self.num_samples = self._num_global_batches() * self.global_batch_size

    def _length(self, idx: int) -> int:
        return self.lengths[idx]

    def _num_groups_for_indices(self, indices):
        if self.drop_last:
            return len(indices) // self.global_batch_size
        return math.ceil(len(indices) / self.global_batch_size) if indices else 0

    def _num_global_batches(self):
        return (
            self._num_groups_for_indices(self.dataset.multimodal_indices)
            + self._num_groups_for_indices(self.dataset.text_indices)
        )

    def _make_groups(self, indices, generator):
        if not indices:
            return []

        order = torch.randperm(len(indices), generator=generator).tolist()
        shuffled = [indices[i] for i in order]
        shuffled.sort(key=self._length, reverse=True)

        if self.drop_last:
            usable = len(shuffled) // self.global_batch_size * self.global_batch_size
            shuffled = shuffled[:usable]
        else:
            remainder = len(shuffled) % self.global_batch_size
            if remainder:
                shuffled.extend(shuffled[: self.global_batch_size - remainder])

        return [
            shuffled[i : i + self.global_batch_size]
            for i in range(0, len(shuffled), self.global_batch_size)
        ]

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        groups = []
        groups.extend(self._make_groups(self.dataset.multimodal_indices, generator))
        groups.extend(self._make_groups(self.dataset.text_indices, generator))

        group_order = torch.randperm(len(groups), generator=generator).tolist()
        ordered_indices = []
        for group_idx in group_order:
            ordered_indices.extend(groups[group_idx])

        return iter(ordered_indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch: int):
        self.epoch = epoch


class TokenBudgetModalityBatchSampler(Sampler):
    def __init__(
        self,
        dataset,
        max_tokens_per_rank: int,
        num_replicas: int,
        rank: int = 0,
        seed: int = 0,
        drop_last: bool = False,
        max_samples_per_rank: Optional[int] = None,
        length_bucket_size: int = 1024,
        group_by_modality: bool = True,
        token_length_floor: int = 1,
        shard_by_rank: bool = True,
    ):
        if max_tokens_per_rank <= 0:
            raise ValueError("max_tokens_per_rank must be positive for dynamic batching.")
        if num_replicas <= 0:
            raise ValueError("num_replicas must be positive.")
        if rank < 0 or rank >= num_replicas:
            raise ValueError("rank must be in [0, num_replicas).")

        self.dataset = dataset
        self.max_tokens_per_rank = max_tokens_per_rank
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.drop_last = drop_last
        self.max_samples_per_rank = max_samples_per_rank
        self.length_bucket_size = max(1, length_bucket_size)
        self.group_by_modality = group_by_modality
        self.token_length_floor = max(1, token_length_floor)
        self.shard_by_rank = shard_by_rank
        self.epoch = 0
        self._cached_epoch = None
        self._cached_global_steps = None

        if not hasattr(dataset, "modality_lengths"):
            raise ValueError("TokenBudgetModalityBatchSampler requires dataset.modality_lengths.")

        self.lengths = [max(abs(int(length)), self.token_length_floor) for length in dataset.modality_lengths]

    def _length(self, idx: int) -> int:
        return self.lengths[idx]

    def _shuffle_and_bucket(self, indices: List[int], generator: torch.Generator) -> List[int]:
        if not indices:
            return []

        order = torch.randperm(len(indices), generator=generator).tolist()
        shuffled = [indices[i] for i in order]
        bucketed = []
        for start in range(0, len(shuffled), self.length_bucket_size):
            bucket = shuffled[start : start + self.length_bucket_size]
            bucket.sort(key=self._length, reverse=True)
            bucketed.extend(bucket)
        return bucketed

    def _make_local_batches(self, indices: List[int]) -> List[List[int]]:
        local_batches = []
        current = []
        current_tokens = 0

        for idx in indices:
            sample_tokens = self._length(idx)
            sample_limit_reached = (
                self.max_samples_per_rank is not None
                and len(current) >= self.max_samples_per_rank
            )
            token_limit_reached = current and current_tokens + sample_tokens > self.max_tokens_per_rank

            if sample_limit_reached or token_limit_reached:
                local_batches.append(current)
                current = []
                current_tokens = 0

            current.append(idx)
            current_tokens += sample_tokens

        if current:
            local_batches.append(current)

        return local_batches

    def _make_global_steps_for_indices(self, indices: List[int], generator: torch.Generator) -> List[List[List[int]]]:
        ordered = self._shuffle_and_bucket(indices, generator)
        local_batches = self._make_local_batches(ordered)
        if not local_batches:
            return []

        remainder = len(local_batches) % self.num_replicas
        if remainder:
            if self.drop_last:
                local_batches = local_batches[: len(local_batches) - remainder]
            else:
                needed = self.num_replicas - remainder
                original_batches = [list(batch) for batch in local_batches]
                local_batches.extend(
                    list(original_batches[i % len(original_batches)])
                    for i in range(needed)
                )

        return [
            local_batches[start : start + self.num_replicas]
            for start in range(0, len(local_batches), self.num_replicas)
        ]

    def _build_global_steps(self) -> List[List[List[int]]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        if self.group_by_modality:
            pools = [
                list(getattr(self.dataset, "multimodal_indices", [])),
                list(getattr(self.dataset, "text_indices", [])),
            ]
        else:
            pools = [list(range(len(self.dataset)))]

        global_steps = []
        for indices in pools:
            global_steps.extend(self._make_global_steps_for_indices(indices, generator))

        if global_steps:
            order = torch.randperm(len(global_steps), generator=generator).tolist()
            global_steps = [global_steps[i] for i in order]

        return global_steps

    @property
    def global_steps(self) -> List[List[List[int]]]:
        if self._cached_epoch != self.epoch or self._cached_global_steps is None:
            self._cached_global_steps = self._build_global_steps()
            self._cached_epoch = self.epoch
        return self._cached_global_steps

    def __iter__(self):
        for global_step in self.global_steps:
            if self.shard_by_rank:
                yield global_step[self.rank]
            else:
                yield from global_step

    def __len__(self):
        if self.shard_by_rank:
            return len(self.global_steps)
        return len(self.global_steps) * self.num_replicas

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self._cached_epoch = None
        self._cached_global_steps = None


@dataclass
class DataCollatorForMoleculeDataset(object):
    """
    为混合分子/文本数据集设计的 DataCollator。
    它能智能处理包含纯文本、纯分子或混合样本的批次。
    """
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        # 1. 填充文本部分 (对所有样本通用)
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]

        # 2. 从批次中的【分子样本】确定最大原子数
        # 【修复】：当batch全是纯文本时，max_atoms至少为1，避免0维tensor导致的问题
        max_atoms = max(
            (len(inst["atomic_numbers"]) for inst in instances if inst.get("is_molecule", False)),
            default=1  # 改为1而不是0
        )

        padded_atomic_numbers = []
        padded_coordinates = []
        molecule_mask = []
        
        # 【【【 新增 cell 列表 】】】
        padded_cells = []

        # 3. 遍历所有样本，填充分子数据或生成虚拟数据
        for instance in instances:
            if instance.get("is_molecule", False):
                # 对于分子样本，按正常方式填充
                num_atoms = len(instance["atomic_numbers"])
                pad_len = max_atoms - num_atoms
                
                padded_z = torch.cat([instance["atomic_numbers"], torch.zeros(pad_len, dtype=torch.long)])
                padded_pos = torch.cat([instance["coordinates"], torch.zeros(pad_len, 3, dtype=torch.float32)])
                mask = torch.cat([torch.ones(num_atoms, dtype=torch.bool), torch.zeros(pad_len, dtype=torch.bool)])
                
                # 【【【 新增代码块开始 】】】
                # 如果存在 cell，则使用它；否则，创建一个全零的虚拟张量
                if "cell" in instance:
                    cell_tensor = instance["cell"]
                else:
                    cell_tensor = torch.zeros(6, dtype=torch.float32)
                padded_cells.append(cell_tensor)
                # 【【【 新增代码块结束 】】】

            else:
                # 对于纯文本样本，生成与 max_atoms 匹配的虚拟 (dummy) 张量
                padded_z = torch.zeros(max_atoms, dtype=torch.long)
                padded_pos = torch.zeros(max_atoms, 3, dtype=torch.float32)
                mask = torch.zeros(max_atoms, dtype=torch.bool)
                
                # 【【【 新增代码块开始 】】】
                # 纯文本样本也需要一个虚拟的 cell 张量来保持批次维度一致
                padded_cells.append(torch.zeros(6, dtype=torch.float32))
                # 【【【 新增代码块结束 】】】

            padded_atomic_numbers.append(padded_z)
            padded_coordinates.append(padded_pos)
            molecule_mask.append(mask)

        # 4. 最终一致性检查
        # 【优化】：只在batch中有分子样本时才进行检查
        has_molecule_in_batch = any(inst.get("is_molecule", False) for inst in instances)
        if has_molecule_in_batch:
            batch_image_tokens = (input_ids == IMAGE_TOKEN_INDEX).sum().item()
            batch_num_atoms = torch.stack(molecule_mask).sum().item()

            assert batch_image_tokens == batch_num_atoms, (
                f"批次中的占位符数量 ({batch_image_tokens}) 与原子总数 ({batch_num_atoms}) 不匹配。请检查数据和预处理逻辑。"
            )

        # 5. 组装最终批次
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
            atomic_numbers=torch.stack(padded_atomic_numbers),
            coordinates=torch.stack(padded_coordinates),
            molecule_mask=torch.stack(molecule_mask),
            # 【【【 新增 cell 到批次中 】】】
            cell=torch.stack(padded_cells)
        )
        return batch

def make_supervised_molecule_data_module(tokenizer: transformers.PreTrainedTokenizer, data_args) -> Dict:
    """创建分子数据集的工厂函数 (现在已兼容混合数据)"""
    train_dataset = LazyMoleculeDataset(json_path=data_args.dataset_use, tokenizer=tokenizer)
    data_collator = DataCollatorForMoleculeDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
