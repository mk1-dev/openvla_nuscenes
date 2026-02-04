"""
scripts/finetune_nuscenes.py
专用于 NuScenes Mini 数据集微调的脚本，使用标准 VLAConfig。
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.distributed as dist
import draccus

from prismatic.conf import DatasetConfig, ModelConfig
from prismatic.conf.vla import VLAConfig, VLARegistry  # 导入配置系统
from prismatic.models import get_llm_backbone_and_tokenizer, get_vision_backbone_and_transform, get_vlm
from prismatic.overwatch import initialize_overwatch
from prismatic.preprocessing import get_dataset_and_collator
from prismatic.training import Metrics, get_train_strategy
from prismatic.util import set_global_seed

overwatch = initialize_overwatch(__name__)

@draccus.wrap()
def main(cfg: VLAConfig) -> None:  # 注意：参数类型是 VLAConfig
    overwatch.info(f"Starting Fine-tuning for VLA ID: {cfg.vla_id}")

    # 1. 分布式设置
    torch.cuda.set_device(device_id := overwatch.local_rank())
    torch.cuda.empty_cache()

    # 2. 设置随机种子，创建运行目录
    worker_init_fn = set_global_seed(cfg.seed if hasattr(cfg, 'seed') else 42, get_worker_init_fn=True)
    run_dir = cfg.run_root_dir / cfg.vla_id
    os.makedirs(run_dir / "checkpoints", exist_ok=True, parents=True)

    # 3. 加载视觉和语言骨干网络
    vision_backbone, image_transform = get_vision_backbone_and_transform(
        cfg.vision_backbone_id,  # 这些属性来自 VLAConfig 或 base_vlm 的解析
        image_resize_strategy="letterbox"  # 可能需要根据配置调整
    )
    # 注意：需要从 cfg 中获取或解析出 llm_backbone_id 和 hf_token
    # 这里假设配置中有相关字段，实际可能需要调整
    llm_backbone, tokenizer = get_llm_backbone_and_tokenizer(
        cfg.llm_backbone_id,
        llm_max_length=2048,
        hf_token=os.environ.get("HF_TOKEN", None)
    )

    # 4. 构建VLM
    vlm = get_vlm(
        cfg.vlm_id,  # 需要根据配置确定
        cfg.arch_specifier,
        vision_backbone,
        llm_backbone,
        enable_mixed_precision_training=cfg.enable_mixed_precision_training,
    )

    # 5. 冻结骨干网络 (根据配置参数)
    vlm.freeze_backbones(
        freeze_vision=cfg.freeze_vision_backbone,
        freeze_llm=cfg.freeze_llm_backbone,
        unfreeze_last_llm_layer=cfg.unfreeze_last_llm_layer
    )

    # 6. 加载预训练权重 (cfg.base_vlm 可能是路径或模型ID)
    vlm.load_from_pretrained(cfg.base_vlm)

    # 7. 创建 NuScenes 数据集
    # 关键：创建 DatasetConfig，其 identifier 必须与 cfg.data_mix 匹配
    dataset_cfg = DatasetConfig(
        dataset_id=cfg.data_mix,  # 这里应是 'nuscenes'
        # 传递数据集特定参数，这些参数应能传递到您的 NuScenesDatasetConfig
        data_dir="./data/processed_nuscenes_mini",
        camera_channels=["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"],
    )
    train_dataset, collator = get_dataset_and_collator(
        stage="finetune",
        dataset_cfg=dataset_cfg,
        image_transform=image_transform,
        tokenizer=tokenizer,
        prompt_builder_fn=llm_backbone.prompt_builder_fn,
    )

    # 8. 创建训练策略并开始训练
    train_strategy = get_train_strategy(
        train_strategy=cfg.train_strategy,
        vlm=vlm,
        device_id=device_id,
        stage="finetune",
        epochs=cfg.epochs,
        global_batch_size=cfg.global_batch_size,
        per_device_batch_size=cfg.per_device_batch_size,
        learning_rate=cfg.learning_rate,
        # ... 传递其他必要参数 ...
        worker_init_fn=worker_init_fn,
    )
    train_strategy.run_setup(run_dir=run_dir, n_train_examples=len(train_dataset))

    metrics = Metrics(("jsonl",), cfg.vla_id, run_dir, {})
    train_strategy.run_training(train_dataset, collator, metrics, stage="finetune")

    metrics.finalize()
    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()