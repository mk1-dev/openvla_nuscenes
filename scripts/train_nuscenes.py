import torch
import hydra
from omegaconf import DictConfig, OmegaConf
import os, sys

# 添加自定义模块路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from experiments.auto_drive.nuscenes_dataset import get_nuscenes_dataset
from prismatic.models import load_model_from_config
from prismatic.trainers import VLATrainer

@hydra.main(version_base=None, config_path="../experiments/auto_drive", config_name="nuscenes_config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    
    # 1. 创建数据集
    train_dataset = get_nuscenes_dataset(
        data_dir=cfg.dataset.data_dir,
        split='train',
        camera_channels=cfg.dataset.camera_channels,
        image_size=tuple(cfg.dataset.image_size)
    )
    
    # 2. 加载模型
    model = load_model_from_config(cfg.model)
    
    # 3. 获取动作统计信息（用于模型初始化）
    action_stats = train_dataset.get_action_stats()
    model.set_action_stats(action_stats)  # 假设模型有此方法
    
    # 4. 创建训练器
    trainer = VLATrainer(
        model=model,
        train_dataset=train_dataset,
        cfg=cfg.training
    )
    
    # 5. 训练
    trainer.train()
    
    # 6. 保存最终模型
    torch.save(
        model.state_dict(),
        os.path.join(cfg.checkpoint.save_dir, 'final_model.pth')
    )

if __name__ == "__main__":
    main()