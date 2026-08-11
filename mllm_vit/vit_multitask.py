"""
Multi-task Vision Transformer for BDD100K
支持场景分类、天气识别、时间识别和多标签物体识别的多任务学习
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel, ViTConfig
from typing import Dict, List, Tuple, Optional, Any
import math


class MultiTaskViTHead(nn.Module):
    """多任务分类头部"""

    def __init__(
        self,
        hidden_size: int,
        num_scene_classes: int = 7,
        num_weather_classes: int = 7,
        num_timeofday_classes: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        # 场景分类头部
        self.scene_classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_scene_classes),
        )

        # 天气识别头部
        self.weather_classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_weather_classes),
        )

        # 时间识别头部
        self.timeofday_classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_timeofday_classes),
        )

    def forward(self, pooled_output: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播"""
        scene_logits = self.scene_classifier(pooled_output)
        weather_logits = self.weather_classifier(pooled_output)
        timeofday_logits = self.timeofday_classifier(pooled_output)

        return {
            "scene_logits": scene_logits,
            "weather_logits": weather_logits,
            "timeofday_logits": timeofday_logits,
        }


class MultiLabelClassificationHead(nn.Module):
    """多标签物体识别头部"""

    def __init__(
        self,
        hidden_size: int,
        num_classes: int = 10,
        dropout: float = 0.1,
        use_global_pool: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_global_pool = use_global_pool

        if use_global_pool:
            # 使用全局平均池化 + 分类头
            self.global_pool = nn.AdaptiveAvgPool1d(1)
            self.classifier = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, num_classes),
            )
        else:
            # 使用简单的线性层（基于CLS token）
            self.classifier = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, num_classes),
            )

    def forward(
        self,
        patch_embeddings: torch.Tensor,
        pooled_output: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            patch_embeddings: [batch_size, num_patches, hidden_size]
            pooled_output: [batch_size, hidden_size] - CLS token (可选)
        """
        if self.use_global_pool:
            # 使用全局平均池化
            # patch_embeddings: [batch_size, num_patches, hidden_size]
            # 转置后进行全局平均池化
            pooled_features = self.global_pool(
                patch_embeddings.transpose(1, 2)
            ).squeeze(-1)
            # pooled_features: [batch_size, hidden_size]
        else:
            # 使用CLS token
            if pooled_output is None:
                raise ValueError(
                    "pooled_output (CLS token) is required when use_global_pool=False"
                )
            pooled_features = pooled_output

        # 多标签分类预测
        object_logits = self.classifier(pooled_features)  # [batch_size, num_classes]

        return {
            "object_logits": object_logits,
            "object_probs": torch.sigmoid(object_logits),  # 多标签概率
        }


class MultiTaskViT(nn.Module):
    """多任务Vision Transformer模型"""

    def __init__(
        self,
        model_name: str = "google/vit-base-patch16-224",
        num_scene_classes: int = 7,
        num_weather_classes: int = 7,
        num_timeofday_classes: int = 4,
        num_object_classes: int = 10,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
        use_global_pool: bool = True,
    ):
        super().__init__()

        # 加载预训练的ViT模型
        self.backbone = ViTModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size

        # 冻结backbone参数（可选）
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 多任务分类头部
        self.classification_head = MultiTaskViTHead(
            hidden_size=hidden_size,
            num_scene_classes=num_scene_classes,
            num_weather_classes=num_weather_classes,
            num_timeofday_classes=num_timeofday_classes,
            dropout=dropout,
        )

        # 多标签物体识别头部
        self.multilabel_head = MultiLabelClassificationHead(
            hidden_size=hidden_size,
            num_classes=num_object_classes,
            dropout=dropout,
            use_global_pool=use_global_pool,
        )

        # 任务权重（可学习的任务平衡参数）
        self.task_weights = nn.Parameter(
            torch.ones(4)
        )  # scene, weather, timeofday, object

    def forward(
        self,
        images: torch.Tensor,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            images: [batch_size, 3, height, width]
            output_attentions: 是否输出注意力权重
            output_hidden_states: 是否输出隐藏状态
        """
        # ViT backbone特征提取
        outputs = self.backbone(
            pixel_values=images,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        # 获取特征
        last_hidden_state = (
            outputs.last_hidden_state
        )  # [batch_size, num_patches + 1, hidden_size]
        pooled_output = outputs.pooler_output  # [batch_size, hidden_size] - CLS token

        # 分离patch embeddings（去除CLS token）
        patch_embeddings = last_hidden_state[
            :, 1:, :
        ]  # [batch_size, num_patches, hidden_size]

        # 多任务分类预测
        classification_outputs = self.classification_head(pooled_output)

        # 多标签物体识别预测
        multilabel_outputs = self.multilabel_head(patch_embeddings, pooled_output)

        # 合并输出
        result = {
            **classification_outputs,
            **multilabel_outputs,
            "task_weights": torch.softmax(self.task_weights, dim=0),
            "pooled_output": pooled_output,
            "patch_embeddings": patch_embeddings,
        }

        if output_attentions:
            result["attentions"] = outputs.attentions
        if output_hidden_states:
            result["hidden_states"] = outputs.hidden_states

        return result


class MultiTaskLoss(nn.Module):
    """多任务损失函数"""

    def __init__(
        self,
        num_object_classes: int = 10,
        object_loss_weight: float = 1.0,
        pos_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_object_classes = num_object_classes
        self.object_loss_weight = object_loss_weight

        # 分类损失（单标签）
        self.classification_loss = nn.CrossEntropyLoss()

        # 多标签分类损失
        self.multilabel_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(
        self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        计算多任务损失

        Args:
            predictions: 模型预测结果
            targets: 真实标签
        """
        device = predictions["object_logits"].device

        # 环境感知分类损失
        scene_loss = F.cross_entropy(
            predictions["scene_logits"], targets["scene_labels"]
        )
        weather_loss = F.cross_entropy(
            predictions["weather_logits"], targets["weather_labels"]
        )
        timeofday_loss = F.cross_entropy(
            predictions["timeofday_logits"], targets["timeofday_labels"]
        )

        # 多标签物体识别损失
        object_logits = predictions["object_logits"]  # [batch_size, num_classes]
        object_targets = targets["object_labels"]  # [batch_size, num_classes]

        object_loss = self.multilabel_loss(object_logits, object_targets)

        # 总损失计算
        total_loss = (
            scene_loss
            + weather_loss
            + timeofday_loss
            + self.object_loss_weight * object_loss
        )

        return {
            "total_loss": total_loss,
            "scene_loss": scene_loss,
            "weather_loss": weather_loss,
            "timeofday_loss": timeofday_loss,
            "object_loss": object_loss,
        }


if __name__ == "__main__":
    # 测试模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiTaskViT(
        model_name="google/vit-base-patch16-224",
        num_scene_classes=7,
        num_weather_classes=7,
        num_timeofday_classes=4,
        num_object_classes=10,
    ).to(device)

    # 测试输入
    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224).to(device)

    # 前向传播
    with torch.no_grad():
        outputs = model(images)

    print("Model outputs:")
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: {value.shape}")
        else:
            print(f"{key}: {value}")

    # 测试损失计算
    loss_fn = MultiTaskLoss(num_object_classes=10)

    targets = {
        "scene_labels": torch.randint(0, 7, (batch_size,)).to(device),
        "weather_labels": torch.randint(0, 7, (batch_size,)).to(device),
        "timeofday_labels": torch.randint(0, 4, (batch_size,)).to(device),
        "object_labels": torch.randint(0, 2, (batch_size, 10))
        .float()
        .to(device),  # 多标签二进制向量
    }

    losses = loss_fn(outputs, targets)

    print("\nLoss components:")
    for key, value in losses.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: {value.item():.4f}")
        else:
            print(f"{key}: {value}")
