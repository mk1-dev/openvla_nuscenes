import torch
import json
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Dict, Any, Optional
import sys

class NuScenesLoraDataset(torch.utils.data.Dataset):
    """
    专为 LoRA 微调 (finetune.py) 设计的 NuScenes 数据集类。
    模仿 DummyDataset/RLDSDataset 的返回格式。
    """
    def __init__(self,
                 data_root_dir: str,
                 action_tokenizer: Any,
                 tokenizer: Any,
                 image_transform: Any,
                 prompt_builder_fn: Any,
                 image_aug: bool = False):
        
        self.data_dir = Path(data_root_dir) / "processed_nuscenes_mini"
        self.action_tokenizer = action_tokenizer
        self.tokenizer = tokenizer
        self.image_transform = image_transform  # processor.image_processor.apply_transform
        self.prompt_builder = prompt_builder_fn()
        self.image_aug = image_aug
        
        # 加载数据清单
        manifest_path = self.data_dir / 'dataset_manifest.json'
        print(f"[DEBUG] Loading manifest from: {manifest_path}")
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        
        # 加载所有episodes
        self.episodes = []
        for chunk_file in manifest['chunk_files'][:1]:  # 调试时只加载第一个chunk
            chunk_path = self.data_dir / chunk_file
            with open(chunk_path, 'r') as f:
                self.episodes.extend(json.load(f))
        
        print(f"[NuScenesLoraDataset] Loaded {len(self.episodes)} episodes from {self.data_dir}")
        
        # 打印第一个样本的键，方便调试
        if len(self.episodes) > 0:
            print(f"[DEBUG] First episode keys: {list(self.episodes[0].keys())}")
            print(f"[DEBUG] Image paths in first episode: {list(self.episodes[0]['image_paths'].keys())}")

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """返回与 RLDSBatchTransform 处理后的样本格式相匹配的字典"""
        episode = self.episodes[idx]
        
        # 1. 加载图像（只取前向摄像头作为简化）
        camera = 'CAM_FRONT'
        img_path_str = episode['image_paths'][camera]
        img_path = Path(img_path_str)
        
        # 处理相对路径
        if not img_path.is_absolute():
            img_path = self.data_dir.parent / img_path_str
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Could not load image {img_path}. Error: {e}")
            image = Image.new('RGB', (224, 224), color=0)
        
        # 应用图像变换（来自processor）
        pixel_values = self.image_transform(image)
        
        # 2. 获取动作并编码为token
        raw_action = np.array(episode['action'], dtype=np.float32)
        
        # 【关键】使用 action_tokenizer 编码动作
        # 检查 action_tokenizer 可用的方法
        print(f"[DEBUG] Action tokenizer type: {type(self.action_tokenizer)}")
        print(f"[DEBUG] Action tokenizer dir: {dir(self.action_tokenizer)}")
        
        # 尝试编码动作（根据实际接口调整）
        try:
            # 方式1：如果 action_tokenizer 有 encode_continuous_action 方法
            action_tokens = self.action_tokenizer.encode_continuous_action(raw_action)
        except AttributeError:
            try:
                # 方式2：如果 action_tokenizer 可以直接调用
                action_tokens = self.action_tokenizer(raw_action)
            except Exception as e:
                print(f"Warning: Failed to encode action. Error: {e}")
                # 临时：返回占位符
                action_tokens = list(range(min(10, len(raw_action))))
        
        # 3. 构建指令文本
        instruction = episode.get('instruction', 'Drive safely.')
        prompt_text = self.prompt_builder(instruction)
        
        # 4. 对文本进行分词（可选，也可以让 collator 处理）
        text_encoding = self.tokenizer(
            prompt_text,
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors=None  # 返回字典
        )
        
        # 返回的格式应模仿 RLDSBatchTransform 的输出
        return {
            'image': image,  # 原始 PIL 图像（如果后续还需要处理）
            'pixel_values': pixel_values,  # 变换后的图像张量
            'instruction': prompt_text,  # 文本指令
            'action': raw_action,  # 原始动作向量
            'action_tokens': action_tokens,  # 编码后的动作token
            'input_ids': text_encoding['input_ids'],  # 文本的 token IDs
            'attention_mask': text_encoding.get('attention_mask', [1]*len(text_encoding['input_ids']))
        }

    def get_statistics(self) -> Dict:
        """返回数据集统计信息（占位符）"""
        return {"dummy": 0}