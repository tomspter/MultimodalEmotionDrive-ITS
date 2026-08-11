"""
BDD100K ViT Multi-task Model Evaluation and Inference
支持模型评估、推理和结果可视化
"""

import os
import json
import argparse
import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from tqdm import tqdm
import yaml

# 同时支持模块方式和目录内直接执行。
try:
    from .bdd100k_dataset import BDD100KMultiTaskDataset, collate_fn
    from .vit_multitask import MultiTaskViT
except ImportError:
    from bdd100k_dataset import BDD100KMultiTaskDataset, collate_fn
    from vit_multitask import MultiTaskViT


class BDD100KEvaluator:
    """BDD100K模型评估器"""

    def __init__(self, config: dict, model_path: str):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 标签映射
        self.scene_labels = {
            0: "city_street",
            1: "highway",
            2: "residential",
            3: "parking_lot",
            4: "gas_stations",
            5: "tunnel",
            6: "undefined",
        }
        self.weather_labels = {
            0: "clear",
            1: "partly_cloudy",
            2: "overcast",
            3: "rainy",
            4: "snowy",
            5: "foggy",
            6: "undefined",
        }
        self.timeofday_labels = {
            0: "daytime",
            1: "dawn/dusk",
            2: "night",
            3: "undefined",
        }

        # 多标签物体类别（示例）
        self.object_labels = {
            0: "person",
            1: "rider",
            2: "car",
            3: "truck",
            4: "bus",
            5: "train",
            6: "motorcycle",
            7: "bicycle",
            8: "traffic_light",
            9: "traffic_sign",
        }

        # 加载模型
        self.model = self._load_model(model_path)

    def _load_model(self, model_path: str) -> torch.nn.Module:
        """加载训练好的模型"""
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

        # 加载权重
        checkpoint = torch.load(model_path, map_location=self.device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        model = model.to(self.device)
        model.eval()

        print(f"Model loaded from {model_path}")
        return model

    def evaluate_dataset(self, dataset_path: str, labels_dir: str, output_dir: str):
        """评估整个数据集"""
        # 创建数据集
        dataset = BDD100KMultiTaskDataset(
            images_dir=dataset_path,
            labels_dir=labels_dir,
            image_size=tuple(self.config["data"]["image_size"]),
            mode="test",
            augmentation=False,
        )

        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=False,
            num_workers=4,
            collate_fn=collate_fn,
        )

        print(f"Evaluating {len(dataset)} images...")

        # 预测结果存储
        scene_preds, scene_targets = [], []
        weather_preds, weather_targets = [], []
        timeofday_preds, timeofday_targets = [], []

        # 多标签分类结果存储
        object_preds = []
        object_targets = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                images = batch["images"].to(self.device)
                scene_labels = batch["scene_labels"].cpu().numpy()
                weather_labels = batch["weather_labels"].cpu().numpy()
                timeofday_labels = batch["timeofday_labels"].cpu().numpy()
                object_labels = batch["object_labels"].cpu().numpy()

                # 模型预测
                outputs = self.model(images)

                # 分类预测
                scene_pred = torch.argmax(outputs["scene_logits"], dim=1).cpu().numpy()
                weather_pred = (
                    torch.argmax(outputs["weather_logits"], dim=1).cpu().numpy()
                )
                timeofday_pred = (
                    torch.argmax(outputs["timeofday_logits"], dim=1).cpu().numpy()
                )

                # 多标签物体识别预测
                object_pred_probs = (
                    outputs["object_probs"].cpu().numpy()
                )  # [batch_size, num_classes]

                scene_preds.extend(scene_pred)
                weather_preds.extend(weather_pred)
                timeofday_preds.extend(timeofday_pred)
                scene_targets.extend(scene_labels)
                weather_targets.extend(weather_labels)
                timeofday_targets.extend(timeofday_labels)

                object_preds.extend(object_pred_probs)
                object_targets.extend(object_labels)

        # 计算分类指标
        self._compute_classification_metrics(
            scene_preds, scene_targets, "Scene", self.scene_labels, output_dir
        )
        self._compute_classification_metrics(
            weather_preds, weather_targets, "Weather", self.weather_labels, output_dir
        )
        self._compute_classification_metrics(
            timeofday_preds,
            timeofday_targets,
            "TimeOfDay",
            self.timeofday_labels,
            output_dir,
        )

        # 计算多标签分类指标
        object_preds_array = np.array(object_preds)
        object_targets_array = np.array(object_targets)
        self._compute_multilabel_metrics(
            object_preds_array,
            object_targets_array,
            "Object",
            self.object_labels,
            output_dir,
        )

        print(f"Evaluation completed. Results saved to {output_dir}")

    def _compute_classification_metrics(
        self, preds, targets, task_name, label_map, output_dir
    ):
        """计算分类指标"""
        accuracy = accuracy_score(targets, preds)
        report = classification_report(
            targets, preds, target_names=list(label_map.values()), output_dict=True
        )

        print(f"\n{task_name} Classification Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(
            classification_report(targets, preds, target_names=list(label_map.values()))
        )

        # 绘制混淆矩阵
        cm = confusion_matrix(targets, preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=list(label_map.values()),
            yticklabels=list(label_map.values()),
        )
        plt.title(f"{task_name} Confusion Matrix")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"{task_name.lower()}_confusion_matrix.png")
        )
        plt.close()

        # 保存结果
        results = {"accuracy": accuracy, "classification_report": report}

        with open(
            os.path.join(output_dir, f"{task_name.lower()}_results.json"), "w"
        ) as f:
            json.dump(results, f, indent=2)

    def _compute_multilabel_metrics(
        self,
        object_preds: np.ndarray,
        object_targets: np.ndarray,
        task_name: str,
        label_map: dict,
        output_dir: str,
        threshold: float = 0.5,
    ):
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

            metrics["precision_per_class"] = precision_per_class.tolist()
            metrics["recall_per_class"] = recall_per_class.tolist()
            metrics["f1_per_class"] = f1_per_class.tolist()
        except:
            num_classes = object_targets.shape[1]
            metrics["precision_per_class"] = [0.0] * num_classes
            metrics["recall_per_class"] = [0.0] * num_classes
            metrics["f1_per_class"] = [0.0] * num_classes

        print(f"\n{task_name} Multi-label Classification Results:")
        print(f"Exact Match: {exact_match:.4f}")
        print(f"Macro F1: {metrics['f1_macro']:.4f}")
        print(f"Micro F1: {metrics['f1_micro']:.4f}")
        print(f"Macro Precision: {metrics['precision_macro']:.4f}")
        print(f"Macro Recall: {metrics['recall_macro']:.4f}")

        # 绘制每个类别的F1分数
        plt.figure(figsize=(12, 6))
        class_names = list(label_map.values())
        f1_scores = metrics["f1_per_class"]

        bars = plt.bar(range(len(class_names)), f1_scores)
        plt.xlabel("Object Classes")
        plt.ylabel("F1 Score")
        plt.title(f"{task_name} Multi-label Classification - F1 Score per Class")
        plt.xticks(range(len(class_names)), class_names, rotation=45)
        plt.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, score in zip(bars, f1_scores):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{score:.3f}",
                ha="center",
                va="bottom",
            )

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{task_name.lower()}_f1_per_class.png"))
        plt.close()

        # 保存结果
        with open(
            os.path.join(output_dir, f"{task_name.lower()}_multilabel_results.json"),
            "w",
        ) as f:
            json.dump(metrics, f, indent=2)

    def predict_single_image(
        self, image_path: str, save_path: str = None, visualize: bool = True
    ):
        """对单张图像进行预测"""
        # 加载和预处理图像
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 简单预处理
        image_resized = cv2.resize(image_rgb, tuple(self.config["data"]["image_size"]))
        image_normalized = image_resized.astype(np.float32) / 255.0

        # 标准化
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_normalized = (image_normalized - mean) / std

        # 转换为tensor
        image_tensor = (
            torch.from_numpy(image_normalized)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )

        # 模型预测
        with torch.no_grad():
            outputs = self.model(image_tensor)

        # 解析分类结果
        scene_logits = outputs["scene_logits"]
        weather_logits = outputs["weather_logits"]
        timeofday_logits = outputs["timeofday_logits"]
        object_probs = outputs["object_probs"]

        scene_pred = torch.argmax(scene_logits, dim=1).item()
        weather_pred = torch.argmax(weather_logits, dim=1).item()
        timeofday_pred = torch.argmax(timeofday_logits, dim=1).item()

        scene_conf = torch.softmax(scene_logits, dim=1)[0, scene_pred].item()
        weather_conf = torch.softmax(weather_logits, dim=1)[0, weather_pred].item()
        timeofday_conf = torch.softmax(timeofday_logits, dim=1)[
            0, timeofday_pred
        ].item()

        # 解析多标签物体识别结果
        object_probs_array = object_probs[0].cpu().numpy()  # [num_classes]
        object_threshold = 0.5
        detected_objects = []

        for i, prob in enumerate(object_probs_array):
            if prob > object_threshold:
                detected_objects.append(
                    {"class": self.object_labels[i], "confidence": prob}
                )

        # 按置信度排序
        detected_objects.sort(key=lambda x: x["confidence"], reverse=True)

        # 构建结果
        results = {
            "scene": {"label": self.scene_labels[scene_pred], "confidence": scene_conf},
            "weather": {
                "label": self.weather_labels[weather_pred],
                "confidence": weather_conf,
            },
            "timeofday": {
                "label": self.timeofday_labels[timeofday_pred],
                "confidence": timeofday_conf,
            },
            "objects": detected_objects,
        }

        # 可视化结果
        if visualize:
            vis_image = self._visualize_predictions(image_rgb, results)

            if save_path:
                cv2.imwrite(save_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
                print(f"Visualization saved to {save_path}")
            else:
                plt.figure(figsize=(12, 8))
                plt.imshow(vis_image)
                plt.axis("off")
                plt.title(
                    f"Scene: {results['scene']['label']}, Weather: {results['weather']['label']}, Time: {results['timeofday']['label']}"
                )
                plt.show()

        return results

    def _visualize_predictions(self, image, results):
        """可视化预测结果"""
        vis_image = image.copy()
        height, width = image.shape[:2]

        # 添加分类结果文本
        text_lines = [
            f"Scene: {results['scene']['label']} ({results['scene']['confidence']:.3f})",
            f"Weather: {results['weather']['label']} ({results['weather']['confidence']:.3f})",
            f"Time: {results['timeofday']['label']} ({results['timeofday']['confidence']:.3f})",
        ]

        # 添加检测到的物体
        if results["objects"]:
            text_lines.append("Objects:")
            for obj in results["objects"][:5]:  # 只显示前5个
                text_lines.append(f"  {obj['class']}: {obj['confidence']:.3f}")
        else:
            text_lines.append("Objects: None detected")

        # 绘制文本背景
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 1
        line_height = 25

        # 计算文本区域大小
        max_width = 0
        for line in text_lines:
            (text_width, text_height), _ = cv2.getTextSize(
                line, font, font_scale, font_thickness
            )
            max_width = max(max_width, text_width)

        # 绘制半透明背景
        overlay = vis_image.copy()
        cv2.rectangle(
            overlay,
            (10, 10),
            (max_width + 20, len(text_lines) * line_height + 20),
            (0, 0, 0),
            -1,
        )
        vis_image = cv2.addWeighted(vis_image, 0.7, overlay, 0.3, 0)

        # 绘制文本
        for i, line in enumerate(text_lines):
            y_pos = 30 + i * line_height
            cv2.putText(
                vis_image,
                line,
                (15, y_pos),
                font,
                font_scale,
                (255, 255, 255),
                font_thickness,
            )

        return vis_image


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

    return config


def main():
    parser = argparse.ArgumentParser(description="BDD100K ViT Model Evaluation")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "bdd100k_vit.yaml"
        ),
        help="Configuration file path",
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["evaluate", "inference"],
        default="evaluate",
        help="Evaluation mode",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Path to dataset images for evaluation",
    )
    parser.add_argument(
        "--labels_dir",
        type=str,
        default=None,
        help="Path to labels directory for evaluation",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        default=None,
        help="Path to single image for inference",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./evaluation_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--save_vis", type=str, default=None, help="Path to save visualization result"
    )

    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 创建评估器
    evaluator = BDD100KEvaluator(config, args.model_path)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == "evaluate":
        if not args.dataset_path or not args.labels_dir:
            raise ValueError(
                "Dataset path and labels directory are required for evaluation mode"
            )

        evaluator.evaluate_dataset(args.dataset_path, args.labels_dir, args.output_dir)

    elif args.mode == "inference":
        if not args.image_path:
            raise ValueError("Image path is required for inference mode")

        results = evaluator.predict_single_image(args.image_path, args.save_vis)

        print("Prediction Results:")
        print(
            f"Scene: {results['scene']['label']} (confidence: {results['scene']['confidence']:.3f})"
        )
        print(
            f"Weather: {results['weather']['label']} (confidence: {results['weather']['confidence']:.3f})"
        )
        print(
            f"Time: {results['timeofday']['label']} (confidence: {results['timeofday']['confidence']:.3f})"
        )
        print(f"Objects: {len(results['objects'])} objects detected")
        for obj in results["objects"][:5]:
            print(f"  {obj['class']}: {obj['confidence']:.3f}")


if __name__ == "__main__":
    main()
