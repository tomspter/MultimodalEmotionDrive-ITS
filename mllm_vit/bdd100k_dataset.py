"""
BDD100K Dataset Loader for Multi-task Learning
支持宏观识别（场景分类、天气识别等）和多标签物体识别的数据加载
"""

import os
import json
import torch
import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Dict, List, Tuple, Optional, Any


class BDD100KMultiTaskDataset(Dataset):
    """
    BDD100K多任务数据集类
    支持场景分类、天气识别和多标签物体识别的联合训练
    """

    # 宏观标签定义
    SCENE_LABELS = {
        "city_street": 0,
        "highway": 1,
        "residential": 2,
        "parking_lot": 3,
        "gas_stations": 4,
        "tunnel": 5,
        "undefined": 6,
    }

    WEATHER_LABELS = {
        "clear": 0,
        "partly_cloudy": 1,
        "overcast": 2,
        "rainy": 3,
        "snowy": 4,
        "foggy": 5,
        "undefined": 6,
    }

    TIMEOFDAY_LABELS = {"daytime": 0, "dawn/dusk": 1, "night": 2, "undefined": 3}

    # 目标类别（BDD100K Road Object Detection官方类别）
    OBJECT_LABELS = {
        "person": 0,
        "rider": 1,
        "car": 2,
        "truck": 3,
        "bus": 4,
        "train": 5,
        "motorcycle": 6,
        "bicycle": 7,
        "traffic_light": 8,
        "traffic_sign": 9,
    }

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        image_size: Tuple[int, int] = (224, 224),
        mode: str = "train",
        augmentation: bool = True,
    ):
        """
        初始化BDD100K数据集

        Args:
            images_dir: 图像文件夹路径
            labels_dir: 标签文件夹路径（每个图像对应一个同名JSON文件）
            image_size: 输入图像尺寸
            mode: 数据集模式 ('train', 'val', 'test')
            augmentation: 是否使用数据增强
        """
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.image_size = image_size
        self.mode = mode
        self.num_object_classes = len(self.OBJECT_LABELS)

        # 验证路径存在
        if not os.path.exists(images_dir):
            print(f"⚠️  Warning: Images directory does not exist: {images_dir}")
        if not os.path.exists(labels_dir):
            print(f"⚠️  Warning: Labels directory does not exist: {labels_dir}")

        # 扫描图像文件
        self.image_list = []
        if os.path.exists(images_dir):
            image_files = [
                f
                for f in os.listdir(images_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            print(f"Found {len(image_files)} image files in {images_dir}")

            for img_file in image_files:
                img_path = os.path.join(images_dir, img_file)
                # 检查对应的标签文件是否存在
                label_file = os.path.splitext(img_file)[0] + ".json"
                label_path = os.path.join(labels_dir, label_file)

                if os.path.exists(img_path) and os.path.exists(label_path):
                    self.image_list.append(
                        {
                            "image_file": img_file,
                            "image_path": img_path,
                            "label_path": label_path,
                        }
                    )
                elif not os.path.exists(label_path):
                    print(f"⚠️  Warning: Missing label file for {img_file}")
        else:
            print(f"❌ Error: Images directory not accessible: {images_dir}")

        # 设置数据增强 (已注释)
        self.transform = self._get_transforms(augmentation and mode == "train")

        print(f"Loaded {len(self.image_list)} images from {images_dir}")

    def _get_transforms(self, augmentation: bool) -> A.Compose:
        """获取数据增强变换"""
        if augmentation:
            transform_list = [
                A.Resize(self.image_size[0], self.image_size[1]),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.ColorJitter(p=0.3),
                A.GaussNoise(p=0.2),
                A.Blur(p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ]
        else:
            transform_list = [
                A.Resize(self.image_size[0], self.image_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ]

        return A.Compose(transform_list)

    def _parse_object_labels(self, annotation: Dict) -> np.ndarray:
        """从标注中解析物体类别，生成多标签向量"""
        # 初始化多标签向量
        object_labels = np.zeros(self.num_object_classes, dtype=np.float32)

        # 从frames[0]['objects']中获取对象
        frames = annotation.get("frames", [])
        if not frames:
            return object_labels

        objects = frames[0].get("objects", [])

        for obj in objects:
            # 只处理有box2d的对象，排除area和lane类别
            if "box2d" in obj:
                category = obj.get("category", "unknown")

                # 跳过非检测对象
                if category.startswith("area/") or category.startswith("lane/"):
                    continue

                # 类别名称标准化
                normalized_category = self._normalize_category_name(category)

                # 标记该类别为存在
                if normalized_category in self.OBJECT_LABELS:
                    class_idx = self.OBJECT_LABELS[normalized_category]
                    object_labels[class_idx] = 1.0

        return object_labels

    def _normalize_category_name(self, category: str) -> str:
        """标准化类别名称"""
        # BDD100K中类别名称的映射
        category_mapping = {
            "traffic sign": "traffic_sign",
            "traffic light": "traffic_light",
        }

        return category_mapping.get(category, category)

    def __len__(self) -> int:
        return len(self.image_list)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """获取单个样本"""
        item_info = self.image_list[idx]

        # 加载图像
        image = cv2.imread(item_info["image_path"])
        if image is None:
            print(f"⚠️  Warning: Failed to load image {item_info['image_path']}")
            # 创建一个默认的黑色图像
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 加载对应的标签文件
        try:
            with open(item_info["label_path"], "r") as f:
                annotation = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, Exception) as e:
            print(f"⚠️  Warning: Failed to load label {item_info['label_path']}: {e}")
            # 创建默认标注
            annotation = {
                "attributes": {
                    "scene": "undefined",
                    "weather": "undefined",
                    "timeofday": "undefined",
                },
                "frames": [{"objects": []}],
                "name": item_info["image_file"],
            }

        # 解析宏观标签
        attributes = annotation.get("attributes", {})
        scene_label = self.SCENE_LABELS.get(attributes.get("scene", "undefined"), 6)
        weather_label = self.WEATHER_LABELS.get(
            attributes.get("weather", "undefined"), 6
        )
        timeofday_label = self.TIMEOFDAY_LABELS.get(
            attributes.get("timeofday", "undefined"), 3
        )

        # 解析多标签物体识别标签
        object_labels = self._parse_object_labels(annotation)

        # 应用数据增强 (已注释 - 如需启用请取消注释)
        transformed = self.transform(image=image)
        image = transformed["image"]

        # 转换为张量并归一化
        image = image.float()
        # ImageNet标准化
        # mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        # std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        # image = (image - mean) / std

        return {
            "image": image,
            "scene_label": torch.tensor(scene_label, dtype=torch.long),
            "weather_label": torch.tensor(weather_label, dtype=torch.long),
            "timeofday_label": torch.tensor(timeofday_label, dtype=torch.long),
            "object_labels": torch.from_numpy(object_labels),  # 多标签向量
            "image_id": annotation.get(
                "name", item_info["image_file"]
            ),  # 使用name字段作为image_id
            "image_name": item_info["image_file"],
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """自定义批处理函数"""
    images = torch.stack([item["image"] for item in batch])
    scene_labels = torch.stack([item["scene_label"] for item in batch])
    weather_labels = torch.stack([item["weather_label"] for item in batch])
    timeofday_labels = torch.stack([item["timeofday_label"] for item in batch])
    object_labels = torch.stack([item["object_labels"] for item in batch])  # 多标签向量

    return {
        "images": images,
        "scene_labels": scene_labels,
        "weather_labels": weather_labels,
        "timeofday_labels": timeofday_labels,
        "object_labels": object_labels,
        "image_ids": [item["image_id"] for item in batch],
        "image_names": [item["image_name"] for item in batch],
    }


def create_bdd100k_dataloaders(
    train_images_dir: str,
    train_labels_dir: str,
    val_images_dir: str,
    val_labels_dir: str,
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (224, 224),
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """创建训练和验证数据加载器"""

    train_dataset = BDD100KMultiTaskDataset(
        images_dir=train_images_dir,
        labels_dir=train_labels_dir,
        image_size=image_size,
        mode="train",
        augmentation=True,
    )

    val_dataset = BDD100KMultiTaskDataset(
        images_dir=val_images_dir,
        labels_dir=val_labels_dir,
        image_size=image_size,
        mode="val",
        augmentation=False,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # 测试数据集加载
    import matplotlib.pyplot as plt

    dataset = BDD100KMultiTaskDataset(
        images_dir="/path/to/bdd100k/images/train",
        labels_dir="/path/to/bdd100k/labels/train",
        image_size=(224, 224),
        mode="train",
    )

    print(f"Dataset size: {len(dataset)}")

    # 显示样本
    sample = dataset[0]
    print(f"Scene: {sample['scene_label']}")
    print(f"Weather: {sample['weather_label']}")
    print(f"Time: {sample['timeofday_label']}")
    print(f"Object labels: {sample['object_labels']}")  # 多标签向量
    print(
        f"Objects present: {sample['object_labels'].nonzero().flatten()}"
    )  # 存在的物体类别
