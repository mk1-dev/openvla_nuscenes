import torch
import json
import pickle
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Dict, List, Optional, Tuple, Any

from torch.utils.data import Dataset

class NuScenesDataset(Dataset):
    """
    OpenVLA框架兼容的NuScenes数据集类。
    核心修改：不再自行定义图像变换，而是使用框架提供的 `vision_transform`。
    """

    def __init__(self,
                 split: str,
                 data_dir: str,
                 vision_transform: Any,  # 【修改1】接收框架提供的标准图像变换
                 camera_channels: Optional[List[str]] = None,
                 **kwargs):
        """
        Args:
            split: 数据集划分，如 'train' 或 'val'。框架会传入此参数。
            data_dir: 处理后的NuScenes数据目录路径。
            vision_transform: 由 `get_vision_backbone_and_transform` 提供的图像变换函数。
            camera_channels: 使用的相机通道列表。
            **kwargs: 接收其他可能由框架传入的参数，保持兼容性。
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.vision_transform = vision_transform  # 【修改2】保存框架的变换

        self.camera_channels = camera_channels or [
            'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'
        ]

        # --- 数据加载逻辑（与之前类似，但可能需调整路径）---
        # 假设您的预处理数据按此结构组织
        manifest_path = self.data_dir / 'dataset_manifest.json'
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)

        self.episodes = []
        for chunk_file in manifest['chunk_files']:
            chunk_path = self.data_dir / chunk_file
            with open(chunk_path, 'r') as f:
                self.episodes.extend(json.load(f))

        # 加载动作统计信息（用于后续可能的反归一化）
        stats_path = self.data_dir / 'action_stats.pkl'
        with open(stats_path, 'rb') as f:
            self.action_stats = pickle.load(f)

        print(f"[NuScenesDataset] Loaded {len(self.episodes)} episodes for split '{split}' from {data_dir}")

    def __len__(self) -> int:
        return len(self.episodes)

    def _load_images(self, episode: Dict) -> torch.Tensor:
        """加载并变换多视角图像。"""
        images = []
        for cam in self.camera_channels:
            img_path = self.data_dir.parent / episode['image_paths'][cam]  # 注意路径调整
            # 【修改3】使用框架的vision_transform，而不是自定义的
            try:
                img = Image.open(img_path).convert('RGB')
                img_tensor = self.vision_transform(img)  # 应用变换
                images.append(img_tensor)
            except Exception as e:
                print(f"Warning: Could not load image {img_path}. Error: {e}")
                # 提供相同尺寸的零张量作为占位符
                dummy_tensor = torch.zeros_like(self.vision_transform(Image.new('RGB', (224, 224))))
                images.append(dummy_tensor)

        # 堆叠: [num_cameras, C, H, W]
        return torch.stack(images, dim=0) if images else torch.tensor([])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        返回一个符合OpenVLA框架期望格式的数据样本。
        框架通常期望的键为：'image', 'text', 'action'。
        """
        episode = self.episodes[idx]

        # 1. 图像
        image_tensor = self._load_images(episode)  # [num_cam, C, H, W]

        # 2. 文本指令
        # 【修改4】确保返回字符串，框架的collator会负责分词
        instruction = episode.get('instruction', 'Drive safely.')

        # 3. 动作标签 (已归一化的)
        # 假设预处理时已归一化并保存，或在这里实时归一化
        raw_action = np.array(episode['action'])
        # 简单示例：使用之前计算的统计量进行归一化
        q01, q99 = np.array(self.action_stats['q01']), np.array(self.action_stats['q99'])
        action_range = q99 - q01
        action_range[action_range < 1e-6] = 1.0
        normalized_action = (raw_action - q01) / action_range
        normalized_action = np.clip(normalized_action, 0.0, 1.0)

        action_tensor = torch.FloatTensor(normalized_action)

        return {
            'image': image_tensor,      # 多相机图像张量
            'text': instruction,        # 字符串指令
            'action': action_tensor,    # 归一化的动作张量
            # 可以保留一些元数据用于调试，但collator可能忽略它们
            'episode_id': episode['episode_id'],
            'raw_action': torch.FloatTensor(raw_action),  # 未归一化的原始动作
        }

# ===== 关键：数据集配置与注册（通常放在另一个文件）=====
# 以下代码通常建议放在 `prismatic/conf/datasets/nuscenes.py` 或类似位置。
# 这里为了清晰，放在同一文件中，但您可能需要根据项目结构拆分。

from dataclasses import dataclass
from prismatic.conf import DatasetConfig, DatasetRegistry

@dataclass
class NuScenesDatasetConfig(DatasetConfig):
    """NuScenes数据集的配置类。"""
    data_dir: str = "./data/processed_nuscenes_mini"  # 默认路径
    camera_channels: List[str] = None

    def __post_init__(self):
        if self.camera_channels is None:
            self.camera_channels = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"]
        super().__post_init__()
        self.identifier = "nuscenes"  # 【关键】此标识符用于在配置中引用数据集
        self.human_name = "NuScenes Autonomous Driving Dataset"

    def make_dataset(self, split: str, vision_transform, **kwargs):
        """框架调用此函数来创建数据集实例。"""
        return NuScenesDataset(
            split=split,
            data_dir=self.data_dir,
            vision_transform=vision_transform,
            camera_channels=self.camera_channels,
            **kwargs
        )

# 【关键】将配置注册到全局注册表，这样`get_dataset_and_collator`才能找到它。
# 您需要确保在项目启动时（例如在训练脚本的__main__中）导入此注册。
DatasetRegistry.register("nuscenes", NuScenesDatasetConfig)