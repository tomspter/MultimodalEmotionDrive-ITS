"""
BDD100K ViT Multi-task Learning Training Script
支持宏观识别和细粒度目标检测的联合训练
"""

import os
import json
import argparse
import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
import yaml

# 同时支持 `python -m mllm_vit.train_bdd100k_vit` 和目录内直接执行。
try:
    from .bdd100k_dataset import BDD100KMultiTaskDataset, collate_fn
    from .mixup_cutmix import MixUpCutMixLoss, create_mixup_cutmix_dataloader
    from .vit_multitask import MultiTaskLoss, MultiTaskViT
except ImportError:
    from bdd100k_dataset import BDD100KMultiTaskDataset, collate_fn
    from mixup_cutmix import MixUpCutMixLoss, create_mixup_cutmix_dataloader
    from vit_multitask import MultiTaskLoss, MultiTaskViT


class BDD100KTrainer:
    """BDD100K多任务训练器"""

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # 设置随机种子
        self._set_seed(config["seed"])

        # 初始化模型
        self.model = self._build_model()

        # 初始化损失函数
        base_criterion = MultiTaskLoss(
            num_object_classes=config["model"]["num_object_classes"],
            object_loss_weight=config["loss"]["object_loss_weight"],
        )

        # 如果使用MixUp/CutMix，包装损失函数
        if config.get("augmentation", {}).get("use_mixup_cutmix", False):
            self.criterion = MixUpCutMixLoss(
                criterion=base_criterion,
                label_smoothing=config["augmentation"].get("label_smoothing", 0.1),
            )
        else:
            self.criterion = base_criterion

        # 初始化优化器和调度器
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        # 混合精度训练
        self.scaler = GradScaler() if config["training"]["use_amp"] else None

        # 数据加载器
        self.train_loader, self.val_loader = self._build_dataloaders()

        # 训练状态
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.best_scene_acc = 0.0
        self.train_losses = []
        self.val_losses = []

        # 创建输出目录
        os.makedirs(config["output_dir"], exist_ok=True)
        os.makedirs(os.path.join(config["output_dir"], "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(config["output_dir"], "logs"), exist_ok=True)

    def _set_seed(self, seed: int):
        """设置随机种子"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    def _build_model(self) -> nn.Module:
        """构建模型"""
        model = MultiTaskViT(
            model_name=self.config["model"]["backbone"],
            num_scene_classes=self.config["model"]["num_scene_classes"],
            num_weather_classes=self.config["model"]["num_weather_classes"],
            num_timeofday_classes=self.config["model"]["num_timeofday_classes"],
            num_object_classes=self.config["model"]["num_object_classes"],
            dropout=self.config["model"]["dropout"],
            freeze_backbone=self.config["model"]["freeze_backbone"],
            use_global_pool=self.config["model"]["use_global_pool"],
        )

        return model.to(self.device)

    def _build_optimizer(self) -> optim.Optimizer:
        """构建优化器"""
        if self.config["optimizer"]["name"] == "adamw":
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config["optimizer"]["lr"],
                weight_decay=self.config["optimizer"]["weight_decay"],
                betas=self.config["optimizer"]["betas"],
            )
        elif self.config["optimizer"]["name"] == "sgd":
            return optim.SGD(
                self.model.parameters(),
                lr=self.config["optimizer"]["lr"],
                momentum=self.config["optimizer"]["momentum"],
                weight_decay=self.config["optimizer"]["weight_decay"],
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config['optimizer']['name']}")

    def _build_scheduler(self):
        """构建学习率调度器"""
        if self.config["scheduler"]["name"] == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config["training"]["num_epochs"],
                eta_min=self.config["scheduler"]["min_lr"],
            )
        elif self.config["scheduler"]["name"] == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config["scheduler"]["step_size"],
                gamma=self.config["scheduler"]["gamma"],
            )
        elif self.config["scheduler"]["name"] == "warmup":
            return optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.config["optimizer"]["lr"],
                total_steps=len(self.train_loader)
                * self.config["training"]["num_epochs"],
                pct_start=self.config["scheduler"]["warmup_pct"],
            )
        else:
            return None

    def _build_dataloaders(self) -> tuple:
        """构建数据加载器"""
        # 创建数据集
        train_dataset = BDD100KMultiTaskDataset(
            images_dir=self.config["data"]["train_images_dir"],
            labels_dir=self.config["data"]["train_labels_dir"],
            image_size=tuple(self.config["data"]["image_size"]),
            mode="train",
            augmentation=True,
        )

        val_dataset = BDD100KMultiTaskDataset(
            images_dir=self.config["data"]["val_images_dir"],
            labels_dir=self.config["data"]["val_labels_dir"],
            image_size=tuple(self.config["data"]["image_size"]),
            mode="val",
            augmentation=False,
        )

        # 获取num_workers，如果数据集很小或者有问题，使用较少的workers
        num_workers = self.config["training"]["num_workers"]
        if len(train_dataset) < 100 or len(val_dataset) < 50:
            print("⚠️  检测到数据集较小，减少工作进程数以提高稳定性")
            num_workers = min(num_workers, 2)

        # 创建训练数据加载器（可能使用MixUp/CutMix）
        if self.config.get("augmentation", {}).get("use_mixup_cutmix", False):
            train_loader = create_mixup_cutmix_dataloader(
                dataset=train_dataset,
                batch_size=self.config["training"]["batch_size"],
                num_workers=num_workers,
                mixup_alpha=self.config["augmentation"].get("mixup_alpha", 0.2),
                cutmix_alpha=self.config["augmentation"].get("cutmix_alpha", 1.0),
                prob=self.config["augmentation"].get("mixup_prob", 0.5),
                shuffle=True,
                pin_memory=True,
                drop_last=True,
            )
        else:
            train_loader = torch.utils.data.DataLoader(
                train_dataset,
                batch_size=self.config["training"]["batch_size"],
                shuffle=True,
                num_workers=num_workers,
                collate_fn=collate_fn,
                pin_memory=True,
                drop_last=True,
            )

        # 创建验证数据加载器（不使用MixUp/CutMix）
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            drop_last=False,
        )

        return train_loader, val_loader

    def train_epoch(self) -> dict:
        """训练一个epoch"""
        self.model.train()

        total_loss = 0.0
        scene_correct = 0
        weather_correct = 0
        timeofday_correct = 0
        total_samples = 0

        losses_dict = {
            "scene_loss": 0.0,
            "weather_loss": 0.0,
            "timeofday_loss": 0.0,
            "object_loss": 0.0,
        }

        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.epoch + 1}/{self.config['training']['num_epochs']}",
        )

        for batch_idx, batch in enumerate(progress_bar):
            # 数据移到设备
            images = batch["images"].to(self.device)

            # 移动标签到设备（考虑MixUp/CutMix的情况）
            if batch.get("use_mixup", False):
                # MixUp/CutMix情况，需要移动target_a和target_b
                for key in [
                    "scene_labels",
                    "weather_labels",
                    "timeofday_labels",
                    "object_labels",
                ]:
                    if key in batch["target_a"]:
                        batch["target_a"][key] = batch["target_a"][key].to(self.device)
                    if key in batch["target_b"]:
                        batch["target_b"][key] = batch["target_b"][key].to(self.device)
                batch["lam"] = batch["lam"]  # lambda已经是标量
            else:
                # 普通情况
                for key in [
                    "scene_labels",
                    "weather_labels",
                    "timeofday_labels",
                    "object_labels",
                ]:
                    if key in batch:
                        batch[key] = batch[key].to(self.device)

            # 对于普通情况，也提取targets用于计算准确率
            if not batch.get("use_mixup", False):
                scene_labels = batch["scene_labels"]
                weather_labels = batch["weather_labels"]
                timeofday_labels = batch["timeofday_labels"]
            else:
                # MixUp/CutMix情况，使用target_a计算准确率
                scene_labels = batch["target_a"]["scene_labels"]
                weather_labels = batch["target_a"]["weather_labels"]
                timeofday_labels = batch["target_a"]["timeofday_labels"]

            self.optimizer.zero_grad()

            # 前向传播（使用混合精度）
            if self.scaler is not None:
                with autocast():
                    outputs = self.model(images)
                    losses = self.criterion(outputs, batch)
                    loss = losses["total_loss"]

                # 反向传播
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                losses = self.criterion(outputs, batch)
                loss = losses["total_loss"]

                # 反向传播
                loss.backward()
                self.optimizer.step()

            # 更新调度器
            if (
                self.scheduler is not None
                and self.config["scheduler"]["name"] == "warmup"
            ):
                self.scheduler.step()

            # 统计信息
            batch_size = images.size(0)
            total_loss += loss.item()
            total_samples += batch_size

            # 分类准确率
            scene_pred = torch.argmax(outputs["scene_logits"], dim=1)
            weather_pred = torch.argmax(outputs["weather_logits"], dim=1)
            timeofday_pred = torch.argmax(outputs["timeofday_logits"], dim=1)

            scene_correct += (scene_pred == scene_labels).sum().item()
            weather_correct += (weather_pred == weather_labels).sum().item()
            timeofday_correct += (timeofday_pred == timeofday_labels).sum().item()

            # 累计各种损失
            for key in losses_dict:
                if key in losses:
                    loss_value = losses[key]
                    if isinstance(loss_value, torch.Tensor):
                        losses_dict[key] += loss_value.item()
                    else:
                        losses_dict[key] += float(loss_value)

            # 更新进度条
            postfix_dict = {
                "scene_loss": f"{losses['scene_loss']:.3f}",
                "weather_loss": f"{losses['weather_loss']:.3f}",
                "time_loss": f"{losses['timeofday_loss']:.3f}",
                "object_loss": f"{losses['object_loss']:.3f}",
                "total_loss": f"{losses['total_loss']:.3f}",
            }

            # 如果使用了MixUp/CutMix，添加相关信息
            # if batch.get('use_mixup', False):
            #     mixup_type = batch.get('mixup_type', 'unknown')
            #     lam = batch.get('lam', 0.0)
            #     postfix_dict['mixup'] = f"{mixup_type}({lam:.2f})"

            progress_bar.set_postfix(postfix_dict)

        # 计算epoch平均值
        avg_loss = total_loss / len(self.train_loader)
        scene_acc = scene_correct / total_samples
        weather_acc = weather_correct / total_samples
        timeofday_acc = timeofday_correct / total_samples

        for key in losses_dict:
            losses_dict[key] /= len(self.train_loader)

        return {
            "avg_loss": avg_loss,
            "scene_acc": scene_acc,
            "weather_acc": weather_acc,
            "timeofday_acc": timeofday_acc,
            **losses_dict,
        }

    def validate_epoch(self) -> dict:
        """验证一个epoch"""
        self.model.eval()

        total_loss = 0.0
        scene_correct = 0
        weather_correct = 0
        timeofday_correct = 0
        total_samples = 0

        scene_preds = []
        weather_preds = []
        timeofday_preds = []
        scene_targets = []
        weather_targets = []
        timeofday_targets = []

        # 多标签分类相关
        object_preds = []
        object_targets = []

        losses_dict = {
            "scene_loss": 0.0,
            "weather_loss": 0.0,
            "timeofday_loss": 0.0,
            "object_loss": 0.0,
        }

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # 数据移到设备
                images = batch["images"].to(self.device)

                # 验证时不使用MixUp/CutMix，直接移动标签
                for key in [
                    "scene_labels",
                    "weather_labels",
                    "timeofday_labels",
                    "object_labels",
                ]:
                    if key in batch:
                        batch[key] = batch[key].to(self.device)

                scene_labels = batch["scene_labels"]
                weather_labels = batch["weather_labels"]
                timeofday_labels = batch["timeofday_labels"]
                object_labels = batch["object_labels"]

                # 前向传播
                outputs = self.model(images)
                losses = self.criterion(outputs, batch)
                loss = losses["total_loss"]

                # 统计信息
                batch_size = images.size(0)
                total_loss += loss.item()
                total_samples += batch_size

                # 分类预测
                scene_pred = torch.argmax(outputs["scene_logits"], dim=1)
                weather_pred = torch.argmax(outputs["weather_logits"], dim=1)
                timeofday_pred = torch.argmax(outputs["timeofday_logits"], dim=1)

                scene_correct += (scene_pred == scene_labels).sum().item()
                weather_correct += (weather_pred == weather_labels).sum().item()
                timeofday_correct += (timeofday_pred == timeofday_labels).sum().item()

                # 保存预测结果用于计算详细指标
                scene_preds.extend(scene_pred.cpu().numpy())
                weather_preds.extend(weather_pred.cpu().numpy())
                timeofday_preds.extend(timeofday_pred.cpu().numpy())
                scene_targets.extend(scene_labels.cpu().numpy())
                weather_targets.extend(weather_labels.cpu().numpy())
                timeofday_targets.extend(timeofday_labels.cpu().numpy())

                # 多标签分类预测和目标
                object_pred_probs = outputs["object_probs"]  # [batch_size, num_classes]
                object_preds.extend(object_pred_probs.cpu().numpy())
                object_targets.extend(object_labels.cpu().numpy())

                # 累计各种损失
                for key in losses_dict:
                    if key in losses:
                        loss_value = losses[key]
                        if isinstance(loss_value, torch.Tensor):
                            losses_dict[key] += loss_value.item()
                        else:
                            losses_dict[key] += float(loss_value)

        # 计算平均值
        avg_loss = total_loss / len(self.val_loader)
        scene_acc = scene_correct / total_samples
        weather_acc = weather_correct / total_samples
        timeofday_acc = timeofday_correct / total_samples

        for key in losses_dict:
            losses_dict[key] /= len(self.val_loader)

        return {
            "avg_loss": avg_loss,
            "scene_acc": scene_acc,
            "weather_acc": weather_acc,
            "timeofday_acc": timeofday_acc,
            "scene_preds": scene_preds,
            "weather_preds": weather_preds,
            "timeofday_preds": timeofday_preds,
            "scene_targets": scene_targets,
            "weather_targets": weather_targets,
            "timeofday_targets": timeofday_targets,
            "object_preds": object_preds,
            "object_targets": object_targets,
            **losses_dict,
        }

    def save_checkpoint(self, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            "epoch": self.epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict()
            if self.scheduler
            else None,
            "best_val_loss": self.best_val_loss,
            "best_scene_acc": self.best_scene_acc,
            "config": self.config,
        }

        # 保存最新的检查点
        torch.save(
            checkpoint,
            os.path.join(self.config["output_dir"], "checkpoints", "latest.pth"),
        )

        # 保存最佳模型
        if is_best:
            torch.save(
                checkpoint,
                os.path.join(self.config["output_dir"], "checkpoints", "best.pth"),
            )

    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if self.scheduler and checkpoint["scheduler_state_dict"]:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            self.epoch = checkpoint["epoch"]
            self.best_val_loss = checkpoint["best_val_loss"]
            self.best_scene_acc = checkpoint["best_scene_acc"]
            print(f"Loaded checkpoint from {checkpoint_path}")
        else:
            print(f"No checkpoint found at {checkpoint_path}")

    def compute_multilabel_metrics(
        self,
        object_preds: np.ndarray,
        object_targets: np.ndarray,
        threshold: float = 0.5,
    ) -> dict:
        """计算多标签分类指标"""
        # 将概率转换为二进制预测
        object_preds_binary = (object_preds > threshold).astype(int)

        # 计算各种指标
        metrics = {}

        # 样本级别的指标（exact match）
        exact_match = np.mean(np.all(object_preds_binary == object_targets, axis=1))
        metrics["exact_match"] = exact_match

        # 类别级别的指标（macro average）
        try:
            precision_macro = precision_score(
                object_targets, object_preds_binary, average="macro", zero_division=0
            )
            recall_macro = recall_score(
                object_targets, object_preds_binary, average="macro", zero_division=0
            )
            f1_macro = f1_score(
                object_targets, object_preds_binary, average="macro", zero_division=0
            )

            metrics["precision_macro"] = precision_macro
            metrics["recall_macro"] = recall_macro
            metrics["f1_macro"] = f1_macro
        except:
            metrics["precision_macro"] = 0.0
            metrics["recall_macro"] = 0.0
            metrics["f1_macro"] = 0.0

        # 微平均指标
        try:
            precision_micro = precision_score(
                object_targets, object_preds_binary, average="micro", zero_division=0
            )
            recall_micro = recall_score(
                object_targets, object_preds_binary, average="micro", zero_division=0
            )
            f1_micro = f1_score(
                object_targets, object_preds_binary, average="micro", zero_division=0
            )

            metrics["precision_micro"] = precision_micro
            metrics["recall_micro"] = recall_micro
            metrics["f1_micro"] = f1_micro
        except:
            metrics["precision_micro"] = 0.0
            metrics["recall_micro"] = 0.0
            metrics["f1_micro"] = 0.0

        # 每个类别的指标
        try:
            precision_per_class = precision_score(
                object_targets, object_preds_binary, average=None, zero_division=0
            )
            recall_per_class = recall_score(
                object_targets, object_preds_binary, average=None, zero_division=0
            )
            f1_per_class = f1_score(
                object_targets, object_preds_binary, average=None, zero_division=0
            )

            metrics["precision_per_class"] = precision_per_class
            metrics["recall_per_class"] = recall_per_class
            metrics["f1_per_class"] = f1_per_class
        except:
            num_classes = object_targets.shape[1]
            metrics["precision_per_class"] = np.zeros(num_classes)
            metrics["recall_per_class"] = np.zeros(num_classes)
            metrics["f1_per_class"] = np.zeros(num_classes)

        return metrics

    def plot_training_history(self):
        """绘制训练历史"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 损失曲线
        axes[0, 0].plot(self.train_losses, label="Train Loss")
        axes[0, 0].plot(self.val_losses, label="Val Loss")
        axes[0, 0].set_title("Training and Validation Loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # 绘制其他指标...

        plt.tight_layout()
        plt.savefig(os.path.join(self.config["output_dir"], "training_history.png"))
        # if self.config['logging']['use_wandb']:
        #     wandb.log({"training_history": fig})
        plt.close()

    def train(self):
        """主训练循环"""
        print("Starting training...")
        print(f"Train samples: {len(self.train_loader.dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")

        # 显示MixUp/CutMix配置
        if self.config.get("augmentation", {}).get("use_mixup_cutmix", False):
            aug_config = self.config["augmentation"]
            print("🎨 Data Augmentation Settings:")
            print(f"  MixUp/CutMix: Enabled")
            print(f"  MixUp Alpha: {aug_config.get('mixup_alpha', 0.2)}")
            print(f"  CutMix Alpha: {aug_config.get('cutmix_alpha', 1.0)}")
            print(f"  Augmentation Probability: {aug_config.get('mixup_prob', 0.5)}")
            print(f"  Switch Probability: {aug_config.get('switch_prob', 0.5)}")
            print(f"  Label Smoothing: {aug_config.get('label_smoothing', 0.1)}")
        else:
            print("🎨 Data Augmentation: Basic augmentation only")

        for epoch in range(self.config["training"]["num_epochs"]):
            self.epoch = epoch

            # 训练
            train_metrics = self.train_epoch()
            self.train_losses.append(train_metrics["avg_loss"])

            # 验证
            val_metrics = self.validate_epoch()
            self.val_losses.append(val_metrics["avg_loss"])

            # 计算多标签分类指标
            if self.config["evaluation"]["compute_multilabel_metrics"]:
                object_preds = np.array(val_metrics["object_preds"])
                object_targets = np.array(val_metrics["object_targets"])
                multilabel_metrics = self.compute_multilabel_metrics(
                    object_preds, object_targets
                )
                val_metrics.update(multilabel_metrics)

            # 更新学习率调度器
            if (
                self.scheduler is not None
                and self.config["scheduler"]["name"] != "warmup"
            ):
                self.scheduler.step()

            # 打印结果
            print(f"\nEpoch {epoch + 1}/{self.config['training']['num_epochs']}")
            print(f"Train Loss: {train_metrics['avg_loss']:.4f}")
            print(f"Val Loss: {val_metrics['avg_loss']:.4f}")
            print(f"Scene Acc: {val_metrics['scene_acc']:.4f}")
            print(f"Weather Acc: {val_metrics['weather_acc']:.4f}")
            print(f"Time Acc: {val_metrics['timeofday_acc']:.4f}")

            # 打印多标签分类指标
            if self.config["evaluation"]["compute_multilabel_metrics"]:
                print(f"Object F1 Macro: {val_metrics['f1_macro']:.4f}")
                print(f"Object F1 Micro: {val_metrics['f1_micro']:.4f}")
                print(f"Object Exact Match: {val_metrics['exact_match']:.4f}")

            # 保存检查点
            is_best = val_metrics["scene_acc"] > self.best_scene_acc
            if is_best:
                self.best_scene_acc = val_metrics["scene_acc"]
                self.best_val_loss = val_metrics["avg_loss"]

            self.save_checkpoint(is_best)

            # 绘制训练历史
            if (epoch + 1) % self.config["logging"]["plot_interval"] == 0:
                self.plot_training_history()

        print("Training completed!")
        print(f"Best validation scene accuracy: {self.best_scene_acc:.4f}")


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 确保数值类型正确
    if "optimizer" in config:
        if "lr" in config["optimizer"]:
            config["optimizer"]["lr"] = float(config["optimizer"]["lr"])
        if "weight_decay" in config["optimizer"]:
            config["optimizer"]["weight_decay"] = float(
                config["optimizer"]["weight_decay"]
            )
        if "betas" in config["optimizer"]:
            config["optimizer"]["betas"] = [
                float(b) for b in config["optimizer"]["betas"]
            ]
        if "momentum" in config["optimizer"]:
            config["optimizer"]["momentum"] = float(config["optimizer"]["momentum"])

    if "scheduler" in config:
        if "min_lr" in config["scheduler"]:
            config["scheduler"]["min_lr"] = float(config["scheduler"]["min_lr"])
        if "gamma" in config["scheduler"]:
            config["scheduler"]["gamma"] = float(config["scheduler"]["gamma"])
        if "warmup_pct" in config["scheduler"]:
            config["scheduler"]["warmup_pct"] = float(config["scheduler"]["warmup_pct"])

    return config


def main():
    parser = argparse.ArgumentParser(description="BDD100K ViT Multi-task Training")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "bdd100k_vit.yaml"
        ),
        help="Configuration file path",
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Resume from checkpoint"
    )
    parser.add_argument(
        "--train-images-dir",
        type=str,
        default=None,
        help="Override data.train_images_dir",
    )
    parser.add_argument(
        "--train-labels-dir",
        type=str,
        default=None,
        help="Override data.train_labels_dir",
    )
    parser.add_argument(
        "--val-images-dir", type=str, default=None, help="Override data.val_images_dir"
    )
    parser.add_argument(
        "--val-labels-dir", type=str, default=None, help="Override data.val_labels_dir"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None, help="Override output_dir"
    )

    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    path_overrides = {
        "train_images_dir": args.train_images_dir,
        "train_labels_dir": args.train_labels_dir,
        "val_images_dir": args.val_images_dir,
        "val_labels_dir": args.val_labels_dir,
    }
    for key, value in path_overrides.items():
        if value is not None:
            config["data"][key] = value
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir

    # 创建训练器
    trainer = BDD100KTrainer(config)

    # 恢复训练
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()
