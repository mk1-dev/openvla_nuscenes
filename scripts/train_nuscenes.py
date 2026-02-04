# scripts/train_nuscenes.py
import torch
import hydra
from omegaconf import DictConfig
from prismatic.conf import ModelConfig, DatasetConfig  # 使用官方配置类
from prismatic.models import get_vlm, get_vision_backbone_and_transform, get_llm_backbone_and_tokenizer
from prismatic.preprocessing import get_dataset_and_collator
from prismatic.training import get_train_strategy, Metrics
from prismatic.overwatch import initialize_overwatch
from prismatic.util import set_global_seed

@hydra.main(config_path="../experiments/auto_drive", config_name="nuscenes_config", version_base="1.3")
def main(cfg: DictConfig):
    # 1. 初始化日志、种子等
    initialize_overwatch(cfg)
    set_global_seed(cfg.training.seed)
    
    # 2. 获取视觉和语言骨干网络（关键步骤！）
    #    框架会通过此函数提供标准的图像变换 (vision_transform)
    vision_backbone, vision_transform = get_vision_backbone_and_transform(cfg.model.vision_backbone)
    llm_backbone, tokenizer = get_llm_backbone_and_tokenizer(cfg.model.llm_backbone)
    
    # 3. 使用官方函数获取数据集和数据整理器
    #    `cfg.dataset` 应是一个 `DatasetConfig` 对象，其中 `name='nuscenes'`
    train_dataset, train_collator = get_dataset_and_collator(
        cfg.dataset,
        split="train",
        vision_transform=vision_transform,  # 使用官方变换
        tokenizer=tokenizer
    )
    
    # 4. 使用官方函数构建VLM模型
    model = get_vlm(
        cfg.model,
        vision_backbone=vision_backbone,
        llm_backbone=llm_backbone,
        tokenizer=tokenizer
    )
    
    # 5. 获取训练策略（如Deepspeed、FSDP等）并开始训练
    train_strategy = get_train_strategy(cfg.training.strategy)
    trainer = train_strategy(
        model=model,
        train_dataset=train_dataset,
        train_collator=train_collator,
        cfg=cfg.training
    )
    trainer.fit()

if __name__ == "__main__":
    main()