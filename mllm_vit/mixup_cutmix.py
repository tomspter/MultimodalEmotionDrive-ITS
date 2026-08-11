"""
MixUp和CutMix数据增强实现
适用于多任务学习（环境感知 + 多标签物体识别）
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Any
import random


class MixUpCutMix:
    """MixUp和CutMix数据增强类"""

    def __init__(
        self,
        mixup_alpha: float = 0.2,
        cutmix_alpha: float = 1.0,
        prob: float = 0.5,
        switch_prob: float = 0.5,
        mode: str = "batch",
        correct_lam: bool = True,
        label_smoothing: float = 0.1,
    ):
        """
        初始化MixUp/CutMix增强

        Args:
            mixup_alpha: MixUp的Beta分布参数
            cutmix_alpha: CutMix的Beta分布参数
            prob: 应用增强的概率
            switch_prob: 在MixUp和CutMix之间切换的概率
            mode: 'batch' 或 'pair' 模式
            correct_lam: 是否根据实际混合区域校正lambda
            label_smoothing: 标签平滑参数
        """
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob
        self.mode = mode
        self.correct_lam = correct_lam
        self.label_smoothing = label_smoothing

    def __call__(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        应用MixUp/CutMix增强

        Args:
            batch: 包含images和labels的批次数据

        Returns:
            增强后的批次数据，包含混合参数
        """
        # 决定是否应用增强
        if random.random() > self.prob:
            return self._add_original_targets(batch)

        # 决定使用MixUp还是CutMix
        use_cutmix = random.random() < self.switch_prob

        if use_cutmix and self.cutmix_alpha > 0:
            return self._apply_cutmix(batch)
        elif self.mixup_alpha > 0:
            return self._apply_mixup(batch)
        else:
            return self._add_original_targets(batch)

    def _add_original_targets(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """添加原始目标（无增强）"""
        return {
            **batch,
            "use_mixup": False,
            "lam": 1.0,
            "target_a": self._extract_targets(batch),
            "target_b": self._extract_targets(batch),
        }

    def _extract_targets(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """提取目标标签"""
        return {
            "scene_labels": batch["scene_labels"],
            "weather_labels": batch["weather_labels"],
            "timeofday_labels": batch["timeofday_labels"],
            "object_labels": batch["object_labels"],
        }

    def _apply_mixup(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """应用MixUp增强"""
        batch_size = batch["images"].size(0)

        # 生成lambda参数
        if self.mixup_alpha > 0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        else:
            lam = 1.0

        # 生成随机索引用于混合
        indices = torch.randperm(batch_size)

        # 混合图像
        mixed_images = lam * batch["images"] + (1 - lam) * batch["images"][indices]

        # 提取原始和混合的目标
        target_a = self._extract_targets(batch)
        target_b = {
            "scene_labels": batch["scene_labels"][indices],
            "weather_labels": batch["weather_labels"][indices],
            "timeofday_labels": batch["timeofday_labels"][indices],
            "object_labels": batch["object_labels"][indices],
        }

        return {
            "images": mixed_images,
            "image_ids": batch["image_ids"],
            "image_names": batch["image_names"],
            "use_mixup": True,
            "mixup_type": "mixup",
            "lam": lam,
            "target_a": target_a,
            "target_b": target_b,
            "indices": indices,
        }

    def _apply_cutmix(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """应用CutMix增强"""
        batch_size = batch["images"].size(0)

        # 生成lambda参数
        if self.cutmix_alpha > 0:
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
        else:
            lam = 1.0

        # 生成随机索引用于混合
        indices = torch.randperm(batch_size)

        # 获取图像尺寸
        _, _, H, W = batch["images"].size()

        # 生成CutMix的裁剪框
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        # 随机选择裁剪框的中心位置
        cx = np.random.randint(W)
        cy = np.random.randint(H)

        # 计算裁剪框边界
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        # 应用CutMix
        mixed_images = batch["images"].clone()
        mixed_images[:, :, bby1:bby2, bbx1:bbx2] = batch["images"][
            indices, :, bby1:bby2, bbx1:bbx2
        ]

        # 根据实际混合区域校正lambda
        if self.correct_lam:
            lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))

        # 提取原始和混合的目标
        target_a = self._extract_targets(batch)
        target_b = {
            "scene_labels": batch["scene_labels"][indices],
            "weather_labels": batch["weather_labels"][indices],
            "timeofday_labels": batch["timeofday_labels"][indices],
            "object_labels": batch["object_labels"][indices],
        }

        return {
            "images": mixed_images,
            "image_ids": batch["image_ids"],
            "image_names": batch["image_names"],
            "use_mixup": True,
            "mixup_type": "cutmix",
            "lam": lam,
            "target_a": target_a,
            "target_b": target_b,
            "indices": indices,
            "bbox": (bbx1, bby1, bbx2, bby2),  # 用于可视化
        }


class MixUpCutMixLoss:
    """适用于MixUp/CutMix的损失函数"""

    def __init__(self, criterion, label_smoothing: float = 0.1):
        """
        初始化MixUp/CutMix损失

        Args:
            criterion: 原始损失函数
            label_smoothing: 标签平滑参数
        """
        self.criterion = criterion
        self.label_smoothing = label_smoothing

    def __call__(
        self, predictions: Dict[str, torch.Tensor], batch: Dict[str, Any]
    ) -> Dict[str, torch.Tensor]:
        """
        计算MixUp/CutMix损失

        Args:
            predictions: 模型预测结果
            batch: 批次数据（包含混合信息）

        Returns:
            损失字典
        """
        if not batch.get("use_mixup", False):
            # 无增强情况，使用原始损失
            targets = {
                "scene_labels": batch["scene_labels"],
                "weather_labels": batch["weather_labels"],
                "timeofday_labels": batch["timeofday_labels"],
                "object_labels": batch["object_labels"],
            }
            return self.criterion(predictions, targets)

        # MixUp/CutMix情况，计算混合损失
        lam = batch["lam"]
        target_a = batch["target_a"]
        target_b = batch["target_b"]

        # 计算对两个目标的损失
        loss_a = self.criterion(predictions, target_a)
        loss_b = self.criterion(predictions, target_b)

        # 混合损失
        mixed_losses = {}
        for key in loss_a.keys():
            if key == "total_loss":
                continue
            mixed_losses[key] = lam * loss_a[key] + (1 - lam) * loss_b[key]

        # 计算总损失
        mixed_losses["total_loss"] = sum(
            loss for key, loss in mixed_losses.items() if key != "total_loss"
        )

        return mixed_losses


def mixup_target(
    target: torch.Tensor, num_classes: int, lam: float, device: torch.device
) -> torch.Tensor:
    """
    为MixUp创建软目标

    Args:
        target: 原始目标标签 [batch_size]
        num_classes: 类别数量
        lam: 混合参数
        device: 设备

    Returns:
        软目标 [batch_size, num_classes]
    """
    batch_size = target.size(0)
    soft_target = torch.zeros(batch_size, num_classes, device=device)
    soft_target.scatter_(1, target.unsqueeze(1), lam)
    return soft_target


def create_mixup_cutmix_dataloader(
    dataset,
    batch_size: int,
    num_workers: int = 4,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 1.0,
    prob: float = 0.5,
    **kwargs,
) -> torch.utils.data.DataLoader:
    """
    创建支持MixUp/CutMix的数据加载器

    Args:
        dataset: 数据集
        batch_size: 批次大小
        num_workers: 工作进程数
        mixup_alpha: MixUp参数
        cutmix_alpha: CutMix参数
        prob: 增强概率
        **kwargs: 其他DataLoader参数

    Returns:
        数据加载器
    """
    from bdd100k_dataset import collate_fn

    # 创建MixUp/CutMix增强器
    mixup_cutmix = MixUpCutMix(
        mixup_alpha=mixup_alpha, cutmix_alpha=cutmix_alpha, prob=prob
    )

    def mixup_collate_fn(batch):
        """自定义的collate函数，应用MixUp/CutMix"""
        # 先使用原始collate_fn
        batch_data = collate_fn(batch)

        # 然后应用MixUp/CutMix
        return mixup_cutmix(batch_data)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=mixup_collate_fn,
        **kwargs,
    )


if __name__ == "__main__":
    # 测试MixUp/CutMix功能
    batch_size = 4
    num_classes_scene = 7
    num_classes_weather = 7
    num_classes_timeofday = 4
    num_classes_object = 10

    # 创建模拟批次数据
    batch = {
        "images": torch.randn(batch_size, 3, 224, 224),
        "scene_labels": torch.randint(0, num_classes_scene, (batch_size,)),
        "weather_labels": torch.randint(0, num_classes_weather, (batch_size,)),
        "timeofday_labels": torch.randint(0, num_classes_timeofday, (batch_size,)),
        "object_labels": torch.randint(0, 2, (batch_size, num_classes_object)).float(),
        "image_ids": [f"img_{i}" for i in range(batch_size)],
        "image_names": [f"img_{i}.jpg" for i in range(batch_size)],
    }

    # 创建MixUp/CutMix增强器
    mixup_cutmix = MixUpCutMix(prob=1.0)  # 始终应用增强用于测试

    # 应用增强
    augmented_batch = mixup_cutmix(batch)

    print("原始批次:")
    print(f"  图像形状: {batch['images'].shape}")
    print(f"  场景标签: {batch['scene_labels']}")

    print("\n增强后批次:")
    print(f"  图像形状: {augmented_batch['images'].shape}")
    print(f"  使用增强: {augmented_batch['use_mixup']}")
    print(f"  增强类型: {augmented_batch.get('mixup_type', 'none')}")
    print(f"  Lambda: {augmented_batch['lam']:.3f}")
    print(f"  目标A场景: {augmented_batch['target_a']['scene_labels']}")
    print(f"  目标B场景: {augmented_batch['target_b']['scene_labels']}")

    if "bbox" in augmented_batch:
        bbox = augmented_batch["bbox"]
        print(f"  CutMix区域: ({bbox[0]}, {bbox[1]}) -> ({bbox[2]}, {bbox[3]})")

    print("\n✅ MixUp/CutMix测试完成！")
