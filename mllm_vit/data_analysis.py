"""
BDD100K数据集分析和可视化工具
提供数据统计、标签分布分析等功能
"""

import os
import json
import argparse
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from tqdm import tqdm


class BDD100KAnalyzer:
    """BDD100K数据集分析器"""

    def __init__(self, images_dir: str, labels_path: str):
        self.images_dir = images_dir
        self.labels_path = labels_path

        # 加载标签数据 - 支持JSON文件或目录格式
        if os.path.isfile(labels_path) and labels_path.endswith(".json"):
            # 单个JSON文件格式
            print(f"Loading labels from JSON file: {labels_path}...")
            with open(labels_path, "r") as f:
                self.annotations = json.load(f)
        elif os.path.isdir(labels_path):
            # 目录格式 - 每个图像对应一个JSON文件
            print(f"Loading labels from directory: {labels_path}...")
            self.annotations = []

            if os.path.exists(images_dir):
                for img_file in os.listdir(images_dir):
                    if img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                        label_file = os.path.splitext(img_file)[0] + ".json"
                        label_path = os.path.join(labels_path, label_file)

                        if os.path.exists(label_path):
                            try:
                                with open(label_path, "r") as f:
                                    annotation = json.load(f)
                                # 添加name字段以保持兼容性
                                annotation["name"] = img_file
                                self.annotations.append(annotation)
                            except Exception as e:
                                print(f"Error loading {label_path}: {e}")
        else:
            raise ValueError(
                f"Labels path must be either a JSON file or a directory: {labels_path}"
            )

        print(f"Loaded {len(self.annotations)} annotations")

    def analyze_dataset_statistics(self) -> Dict:
        """分析数据集基本统计信息"""
        stats = {
            "total_images": len(self.annotations),
            "scene_distribution": Counter(),
            "weather_distribution": Counter(),
            "timeofday_distribution": Counter(),
            "object_distribution": Counter(),
            "objects_per_image": [],
            "image_sizes": [],
        }

        print("Analyzing dataset statistics...")

        for ann in tqdm(self.annotations):
            # 图像基本信息
            img_path = os.path.join(self.images_dir, ann["name"])
            if os.path.exists(img_path):
                try:
                    img = Image.open(img_path)
                    stats["image_sizes"].append(img.size)
                except:
                    continue

            # 宏观属性统计
            attributes = ann.get("attributes", {})
            scene = attributes.get("scene", "undefined")
            weather = attributes.get("weather", "undefined")
            timeofday = attributes.get("timeofday", "undefined")

            stats["scene_distribution"][scene] += 1
            stats["weather_distribution"][weather] += 1
            stats["timeofday_distribution"][timeofday] += 1

            # 目标检测统计
            frames = ann.get("frames", [])
            num_objects = 0

            if frames:
                objects = frames[0].get("objects", [])
                for obj in objects:
                    if "box2d" in obj:
                        category = obj.get("category", "unknown")
                        # 跳过area和lane类别
                        if not (
                            category.startswith("area/") or category.startswith("lane/")
                        ):
                            stats["object_distribution"][category] += 1
                            num_objects += 1

            stats["objects_per_image"].append(num_objects)

        return stats

    def plot_label_distributions(self, stats: Dict, output_dir: str):
        """绘制标签分布图"""
        os.makedirs(output_dir, exist_ok=True)

        # 设置绘图风格
        plt.style.use("seaborn-v0_8")
        sns.set_palette("husl")

        # 1. 场景分布
        fig, ax = plt.subplots(figsize=(10, 6))
        scenes = list(stats["scene_distribution"].keys())
        scene_counts = list(stats["scene_distribution"].values())

        bars = ax.bar(scenes, scene_counts)
        ax.set_title("Scene Distribution", fontsize=16, fontweight="bold")
        ax.set_xlabel("Scene Type", fontsize=12)
        ax.set_ylabel("Number of Images", fontsize=12)
        ax.tick_params(axis="x", rotation=45)

        # 添加数值标签
        for bar, count in zip(bars, scene_counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 50,
                str(count),
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "scene_distribution.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 2. 天气分布
        fig, ax = plt.subplots(figsize=(10, 6))
        weathers = list(stats["weather_distribution"].keys())
        weather_counts = list(stats["weather_distribution"].values())

        bars = ax.bar(weathers, weather_counts, color="skyblue")
        ax.set_title("Weather Distribution", fontsize=16, fontweight="bold")
        ax.set_xlabel("Weather Condition", fontsize=12)
        ax.set_ylabel("Number of Images", fontsize=12)
        ax.tick_params(axis="x", rotation=45)

        for bar, count in zip(bars, weather_counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 50,
                str(count),
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "weather_distribution.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 3. 时间分布
        fig, ax = plt.subplots(figsize=(8, 6))
        times = list(stats["timeofday_distribution"].keys())
        time_counts = list(stats["timeofday_distribution"].values())

        colors = ["gold", "orange", "navy", "gray"][: len(times)]
        bars = ax.bar(times, time_counts, color=colors)
        ax.set_title("Time of Day Distribution", fontsize=16, fontweight="bold")
        ax.set_xlabel("Time of Day", fontsize=12)
        ax.set_ylabel("Number of Images", fontsize=12)

        for bar, count in zip(bars, time_counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 50,
                str(count),
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "timeofday_distribution.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 4. 目标类别分布（Top 20）
        fig, ax = plt.subplots(figsize=(15, 8))

        # 获取最常见的20个类别
        top_objects = dict(stats["object_distribution"].most_common(20))
        objects = list(top_objects.keys())
        object_counts = list(top_objects.values())

        bars = ax.bar(objects, object_counts)
        ax.set_title(
            "Object Category Distribution (Top 20)", fontsize=16, fontweight="bold"
        )
        ax.set_xlabel("Object Category", fontsize=12)
        ax.set_ylabel("Number of Instances", fontsize=12)
        ax.tick_params(axis="x", rotation=45)

        for bar, count in zip(bars, object_counts):
            if count > max(object_counts) * 0.05:  # 只显示较大的数值
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(object_counts) * 0.01,
                    str(count),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "object_distribution.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 5. 每张图像目标数量分布
        fig, ax = plt.subplots(figsize=(10, 6))

        objects_per_image = stats["objects_per_image"]
        ax.hist(objects_per_image, bins=50, edgecolor="black", alpha=0.7)
        ax.set_title("Objects per Image Distribution", fontsize=16, fontweight="bold")
        ax.set_xlabel("Number of Objects", fontsize=12)
        ax.set_ylabel("Number of Images", fontsize=12)
        ax.axvline(
            np.mean(objects_per_image),
            color="red",
            linestyle="--",
            label=f"Mean: {np.mean(objects_per_image):.1f}",
        )
        ax.legend()

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "objects_per_image.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        print(f"Distribution plots saved to {output_dir}")

    def analyze_image_properties(self, stats: Dict, output_dir: str):
        """分析图像属性"""
        if not stats["image_sizes"]:
            print("No image size data available")
            return

        # 图像尺寸分析
        widths = [size[0] for size in stats["image_sizes"]]
        heights = [size[1] for size in stats["image_sizes"]]
        aspect_ratios = [w / h for w, h in stats["image_sizes"]]

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 宽度分布
        axes[0, 0].hist(widths, bins=30, edgecolor="black", alpha=0.7)
        axes[0, 0].set_title("Image Width Distribution")
        axes[0, 0].set_xlabel("Width (pixels)")
        axes[0, 0].set_ylabel("Count")
        axes[0, 0].axvline(
            np.mean(widths),
            color="red",
            linestyle="--",
            label=f"Mean: {np.mean(widths):.0f}",
        )
        axes[0, 0].legend()

        # 高度分布
        axes[0, 1].hist(heights, bins=30, edgecolor="black", alpha=0.7)
        axes[0, 1].set_title("Image Height Distribution")
        axes[0, 1].set_xlabel("Height (pixels)")
        axes[0, 1].set_ylabel("Count")
        axes[0, 1].axvline(
            np.mean(heights),
            color="red",
            linestyle="--",
            label=f"Mean: {np.mean(heights):.0f}",
        )
        axes[0, 1].legend()

        # 宽高比分布
        axes[1, 0].hist(aspect_ratios, bins=30, edgecolor="black", alpha=0.7)
        axes[1, 0].set_title("Aspect Ratio Distribution")
        axes[1, 0].set_xlabel("Width/Height Ratio")
        axes[1, 0].set_ylabel("Count")
        axes[1, 0].axvline(
            np.mean(aspect_ratios),
            color="red",
            linestyle="--",
            label=f"Mean: {np.mean(aspect_ratios):.2f}",
        )
        axes[1, 0].legend()

        # 尺寸散点图
        axes[1, 1].scatter(widths, heights, alpha=0.5, s=1)
        axes[1, 1].set_title("Width vs Height")
        axes[1, 1].set_xlabel("Width (pixels)")
        axes[1, 1].set_ylabel("Height (pixels)")

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "image_properties.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def generate_report(self, stats: Dict, output_dir: str):
        """生成分析报告"""
        report = f"""
# BDD100K Dataset Analysis Report

## Dataset Overview
- **Total Images**: {stats["total_images"]:,}
- **Images with Valid Paths**: {len(stats["image_sizes"]):,}

## Label Distribution

### Scene Categories
"""
        for scene, count in stats["scene_distribution"].most_common():
            percentage = (count / stats["total_images"]) * 100
            report += f"- **{scene}**: {count:,} ({percentage:.1f}%)\n"

        report += "\n### Weather Conditions\n"
        for weather, count in stats["weather_distribution"].most_common():
            percentage = (count / stats["total_images"]) * 100
            report += f"- **{weather}**: {count:,} ({percentage:.1f}%)\n"

        report += "\n### Time of Day\n"
        for time, count in stats["timeofday_distribution"].most_common():
            percentage = (count / stats["total_images"]) * 100
            report += f"- **{time}**: {count:,} ({percentage:.1f}%)\n"

        report += "\n## Object Detection Statistics\n"
        report += f"- **Total Object Instances**: {sum(stats['object_distribution'].values()):,}\n"
        report += (
            f"- **Unique Object Categories**: {len(stats['object_distribution'])}\n"
        )
        report += f"- **Average Objects per Image**: {np.mean(stats['objects_per_image']):.1f}\n"
        report += (
            f"- **Max Objects in Single Image**: {max(stats['objects_per_image'])}\n"
        )

        report += "\n### Top 10 Object Categories\n"
        for obj, count in stats["object_distribution"].most_common(10):
            percentage = (count / sum(stats["object_distribution"].values())) * 100
            report += f"- **{obj}**: {count:,} ({percentage:.1f}%)\n"

        if stats["image_sizes"]:
            widths = [size[0] for size in stats["image_sizes"]]
            heights = [size[1] for size in stats["image_sizes"]]
            aspect_ratios = [w / h for w, h in stats["image_sizes"]]

            report += "\n## Image Properties\n"
            report += f"- **Average Width**: {np.mean(widths):.0f} pixels\n"
            report += f"- **Average Height**: {np.mean(heights):.0f} pixels\n"
            report += f"- **Average Aspect Ratio**: {np.mean(aspect_ratios):.2f}\n"
            report += f"- **Most Common Resolution**: {max(set(stats['image_sizes']), key=stats['image_sizes'].count)}\n"

        # 保存报告
        with open(os.path.join(output_dir, "analysis_report.md"), "w") as f:
            f.write(report)

        print(f"Analysis report saved to {output_dir}/analysis_report.md")

    def create_sample_visualization(self, output_dir: str, num_samples: int = 9):
        """创建样本可视化"""
        # 随机选择样本
        sample_indices = np.random.choice(
            len(self.annotations),
            min(num_samples, len(self.annotations)),
            replace=False,
        )

        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        axes = axes.flatten()

        for i, idx in enumerate(sample_indices):
            if i >= len(axes):
                break

            ann = self.annotations[idx]
            img_path = os.path.join(self.images_dir, ann["name"])

            if os.path.exists(img_path):
                try:
                    # 加载图像
                    image = cv2.imread(img_path)
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                    # 绘制检测框
                    labels = ann.get("labels", [])
                    for label in labels:
                        if "box2d" in label:
                            box = label["box2d"]
                            x1, y1, x2, y2 = (
                                int(box["x1"]),
                                int(box["y1"]),
                                int(box["x2"]),
                                int(box["y2"]),
                            )
                            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)

                    # 显示图像
                    axes[i].imshow(image)

                    # 添加标题
                    attributes = ann.get("attributes", {})
                    title = f"Scene: {attributes.get('scene', 'N/A')}\n"
                    title += f"Weather: {attributes.get('weather', 'N/A')}\n"
                    title += f"Time: {attributes.get('timeofday', 'N/A')}"

                    axes[i].set_title(title, fontsize=8)
                    axes[i].axis("off")

                except Exception as e:
                    axes[i].text(
                        0.5,
                        0.5,
                        f"Error loading\n{ann['name']}",
                        ha="center",
                        va="center",
                        transform=axes[i].transAxes,
                    )
                    axes[i].axis("off")
            else:
                axes[i].text(
                    0.5,
                    0.5,
                    f"File not found\n{ann['name']}",
                    ha="center",
                    va="center",
                    transform=axes[i].transAxes,
                )
                axes[i].axis("off")

        # 隐藏未使用的子图
        for i in range(len(sample_indices), len(axes)):
            axes[i].axis("off")

        plt.suptitle("BDD100K Dataset Samples", fontsize=16, fontweight="bold")
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "sample_visualization.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        print(f"Sample visualization saved to {output_dir}/sample_visualization.png")


def main():
    parser = argparse.ArgumentParser(description="BDD100K Dataset Analysis Tool")
    parser.add_argument(
        "--images_dir", type=str, required=True, help="Path to images directory"
    )
    parser.add_argument(
        "--labels_file",
        type=str,
        required=True,
        help="Path to labels JSON file or directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data_analysis_results",
        help="Output directory for analysis results",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of sample images to visualize",
    )

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 创建分析器
    analyzer = BDD100KAnalyzer(args.images_dir, args.labels_file)

    # 分析数据集
    print("Analyzing dataset...")
    stats = analyzer.analyze_dataset_statistics()

    # 生成可视化
    print("Generating visualizations...")
    analyzer.plot_label_distributions(stats, args.output_dir)
    analyzer.analyze_image_properties(stats, args.output_dir)
    analyzer.create_sample_visualization(args.output_dir, args.num_samples)

    # 生成报告
    print("Generating analysis report...")
    analyzer.generate_report(stats, args.output_dir)

    print(f"Analysis completed! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
