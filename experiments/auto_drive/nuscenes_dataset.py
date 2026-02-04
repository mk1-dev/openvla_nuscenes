import torch
from torch.utils.data import Dataset
import json, pickle
from pathlib import Path
from PIL import Image
import numpy as np
from typing import Dict, List, Optional, Tuple
from prismatic.transforms import get_image_transform

class NuScenesDataset(Dataset):
    """OpenVLA 兼容的 NuScenes 数据集类"""
    
    def __init__(self, 
                 data_dir: str,
                 split: str = 'train',
                 num_frames: int = 1,
                 camera_channels: List[str] = None,
                 image_size: Tuple[int, int] = (224, 224)):
        
        self.data_dir = Path(data_dir)
        self.split = split
        self.num_frames = num_frames
        self.camera_channels = camera_channels or ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']
        self.image_size = image_size
        
        # 加载数据集清单
        with open(self.data_dir / 'dataset_manifest.json', 'r') as f:
            manifest = json.load(f)
        
        # 加载所有数据块
        self.episodes = []
        for chunk_file in manifest['chunk_files']:
            chunk_path = self.data_dir / chunk_file
            with open(chunk_path, 'r') as f:
                self.episodes.extend(json.load(f))
        
        # 加载动作统计信息（用于归一化）
        stats_path = self.data_dir / 'action_stats.pkl'
        with open(stats_path, 'rb') as f:
            self.action_stats = pickle.load(f)
        
        # OpenVLA 图像变换
        self.image_transform = get_image_transform(
            is_train=(split == 'train'),
            input_resolution=image_size
        )
        
        print(f"Loaded {len(self.episodes)} episodes from {data_dir}")
    
    def __len__(self) -> int:
        return len(self.episodes)
    
    def _load_and_transform_image(self, image_path: str) -> torch.Tensor:
        """加载并变换单个图像"""
        image = Image.open(image_path).convert('RGB')
        return self.image_transform(image)
    
    def _normalize_action(self, action: np.ndarray) -> np.ndarray:
        """使用数据集统计量归一化动作"""
        # 使用分位数归一化 (OpenVLA 常用方式)
        q01 = np.array(self.action_stats['q01'])
        q99 = np.array(self.action_stats['q99'])
        
        # 防止除零
        range_vals = q99 - q01
        range_vals[range_vals < 1e-6] = 1.0
        
        normalized = (action - q01) / range_vals
        normalized = np.clip(normalized, 0.0, 1.0)
        return normalized
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        episode = self.episodes[idx]
        
        # 加载多视角图像
        images = []
        for cam_channel in self.camera_channels:
            if cam_channel in episode['image_paths']:
                img_path = episode['image_paths'][cam_channel]
                img_tensor = self._load_and_transform_image(img_path)
                images.append(img_tensor)
        
        # 堆叠图像: [num_cameras, C, H, W]
        if images:
            images = torch.stack(images, dim=0)
        else:
            # 如果没有图像，创建占位符
            images = torch.zeros(len(self.camera_channels), 3, 
                               self.image_size[0], self.image_size[1])
        
        # 动作标签
        action = np.array(episode['action'])
        action_normalized = self._normalize_action(action)
        action_tensor = torch.FloatTensor(action_normalized)
        
        # 语言指令
        instruction = episode.get('instruction', 'Drive safely.')
        
        return {
            'image': images,  # 多视角图像
            'text': instruction,
            'action': action_tensor,
            'episode_id': episode['episode_id'],
            'sample_token': episode['sample_token'],
            'raw_action': torch.FloatTensor(action)  # 未归一化的动作，用于评估
        }
    
    def get_action_stats(self) -> Dict:
        """获取动作统计信息（用于模型初始化）"""
        return self.action_stats

# 为方便起见，创建数据集构建函数
def get_nuscenes_dataset(data_dir: str, split: str = 'train', **kwargs):
    return NuScenesDataset(data_dir=data_dir, split=split, **kwargs)