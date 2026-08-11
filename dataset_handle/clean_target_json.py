#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据清理脚本
处理test_total_target_v2.csv, val_total_target_v2.csv, train_total_target_v2.csv
清理target列中的回车、缩进、空格等格式字符
"""

import json
import argparse

import pandas as pd
import re
import os
from tqdm import tqdm


class TargetTextCleaner:
    """Target文本清理器"""

    def __init__(
        self,
        data_dir=".",
        file_pairs=None,
        target_column="target",
        allow_invalid_json=False,
    ):
        """
        初始化清理器

        Args:
            data_dir: 数据文件所在目录
        """
        self.data_dir = data_dir
        self.target_column = target_column
        self.allow_invalid_json = allow_invalid_json
        self.file_pairs = file_pairs or [
            ("test_total_target_v2.csv", "test_total_target_v2_json.csv"),
            ("val_total_target_v2.csv", "val_total_target_v2_json.csv"),
            ("train_total_target_v2.csv", "train_total_target_v2_json.csv"),
        ]

    def clean_text(self, text):
        """
        将多行JSON文本转换为单行紧缩JSON格式

        Args:
            text: 输入文本（可能是多行JSON格式）

        Returns:
            单行紧缩JSON格式的文本
        """
        if pd.isna(text) or text == "":
            return text

        text = str(text).strip()

        try:
            # 尝试解析为JSON对象
            json_obj = json.loads(text)
            # 转换为单行紧缩格式（无额外空格和换行）
            compact_json = json.dumps(
                json_obj, ensure_ascii=False, separators=(",", ":")
            )
            return compact_json
        except json.JSONDecodeError as error:
            if not self.allow_invalid_json:
                raise ValueError(
                    "target 不是有效 JSON；已停止写出，避免无效监督数据进入训练集。"
                ) from error

            # 仅在显式允许时保留旧的文本清理行为。
            print(f"⚠️  不是JSON格式，按 --allow-invalid-json 保留: {text[:50]}...")

            # 1. 移除回车符（\r\n, \n, \r）
            text = re.sub(r"[\r\n]+", " ", text)

            # 2. 移除制表符和多余的空格
            text = re.sub(r"[\t]+", " ", text)

            # 3. 移除行首行尾的空格
            text = text.strip()

            # 4. 将多个连续空格替换为单个空格
            text = re.sub(r"\s+", " ", text)

            # 5. 移除特殊的Unicode空白字符
            text = re.sub(
                r"[\u00A0\u2000-\u200F\u2028\u2029\u202F\u205F\u3000]", " ", text
            )

            # 6. 再次清理多余空格
            text = re.sub(r"\s+", " ", text).strip()

            return text
        except Exception as e:
            print(f"⚠️  处理文本时出错: {e}, 返回原始文本")
            return text

    def process_file(self, input_file, output_file):
        """
        处理单个文件

        Args:
            input_file: 输入文件路径
            output_file: 输出文件路径
        """
        input_path = (
            input_file
            if os.path.isabs(input_file)
            else os.path.join(self.data_dir, input_file)
        )
        output_path = (
            output_file
            if os.path.isabs(output_file)
            else os.path.join(self.data_dir, output_file)
        )

        # 检查输入文件是否存在
        if not os.path.exists(input_path):
            print(f"⚠️  文件不存在: {input_path}")
            return False

        print(f"\n正在处理: {input_file}")

        try:
            # 读取数据
            print(f"正在读取文件: {input_path}")
            df = pd.read_csv(input_path)
            print(f"✓ 读取完成，共 {len(df)} 条记录")

            # 检查是否存在目标列
            if self.target_column not in df.columns:
                print(f"❌ 文件 {input_file} 中没有找到'{self.target_column}'列")
                print(f"可用列: {list(df.columns)}")
                return False

            # 统计清理前的信息
            original_target_samples = df[self.target_column].head(3).tolist()

            # 清理目标列
            print(f"正在清理{self.target_column}列...")
            tqdm.pandas(desc="清理进度")
            df[self.target_column] = df[self.target_column].progress_apply(
                self.clean_text
            )

            # 统计清理后的信息
            cleaned_target_samples = df[self.target_column].head(3).tolist()

            # 保存清理后的数据
            print(f"正在保存到: {output_path}")
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            df.to_csv(output_path, index=False)
            print(f"✓ 保存完成")

            # 显示清理前后对比
            print("\n清理前后对比 (前3条记录):")
            for i, (original, cleaned) in enumerate(
                zip(original_target_samples, cleaned_target_samples)
            ):
                print(f"\n记录 {i + 1}:")
                print(f"原始: {repr(original)[:100]}...")
                print(f"清理: {repr(cleaned)[:100]}...")

            # 统计信息
            original_lengths = df[self.target_column].apply(
                lambda x: len(str(x)) if pd.notna(x) else 0
            )
            print(f"\n统计信息:")
            print(f"  平均文本长度: {original_lengths.mean():.2f} 字符")
            print(f"  最长文本: {original_lengths.max()} 字符")
            print(f"  最短文本: {original_lengths.min()} 字符")
            print(f"  空值数量: {df[self.target_column].isna().sum()}")

            return True

        except Exception as e:
            print(f"❌ 处理文件 {input_file} 时出错: {e}")
            return False

    def clean_all_files(self):
        """清理所有文件"""
        print("开始清理所有target文本文件")
        print("=" * 50)

        success_count = 0
        total_count = len(self.file_pairs)

        for input_file, output_file in self.file_pairs:
            if self.process_file(input_file, output_file):
                success_count += 1
            else:
                print(f"❌ 处理 {input_file} 失败")

        print(f"\n处理完成!")
        print(f"成功处理: {success_count}/{total_count} 个文件")

        if success_count == total_count:
            print("✓ 所有文件处理成功")
        else:
            print("⚠️  部分文件处理失败，请检查上述错误信息")

        return success_count == total_count

    def preview_cleaning(self, file_name, num_samples=5):
        """
        预览清理效果，不保存文件

        Args:
            file_name: 文件名
            num_samples: 预览样本数量
        """
        input_path = (
            file_name
            if os.path.isabs(file_name)
            else os.path.join(self.data_dir, file_name)
        )

        if not os.path.exists(input_path):
            print(f"⚠️  文件不存在: {input_path}")
            return

        print(f"\n预览清理效果: {file_name}")
        print("-" * 40)

        try:
            df = pd.read_csv(input_path)

            if self.target_column not in df.columns:
                print(f"❌ 文件中没有'{self.target_column}'列")
                return

            # 随机选择样本进行预览
            samples = df[self.target_column].dropna().head(num_samples)

            for i, original_text in enumerate(samples):
                cleaned_text = self.clean_text(original_text)

                print(f"\n样本 {i + 1}:")
                print(
                    f"原始 ({len(str(original_text))} 字符): {repr(str(original_text)[:150])}..."
                )
                print(f"清理 ({len(cleaned_text)} 字符): {repr(cleaned_text[:150])}...")

                if original_text != cleaned_text:
                    print("  → 有变化")
                else:
                    print("  → 无变化")

        except Exception as e:
            print(f"❌ 预览时出错: {e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="清理 target 列中的 JSON/文本格式字符，生成 *_json.csv。"
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="CSV 所在目录。",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["test", "val", "train"],
        help="批量处理的 split，默认: test val train。",
    )
    parser.add_argument(
        "--input-template",
        default="{split}_total_target_v2.csv",
        help="输入文件名模板，可使用 {split}。",
    )
    parser.add_argument(
        "--output-template",
        default="{split}_total_target_v2_json.csv",
        help="输出文件名模板，可使用 {split}。",
    )
    parser.add_argument("--input-csv", help="单文件输入 CSV。提供后忽略 --splits。")
    parser.add_argument(
        "--output-csv", help="单文件输出 CSV。与 --input-csv 搭配使用。"
    )
    parser.add_argument(
        "--target-column", default="target", help="要清理的列名，默认: target。"
    )
    parser.add_argument(
        "--preview", action="store_true", help="只预览清理效果，不保存文件。"
    )
    parser.add_argument(
        "--allow-invalid-json",
        action="store_true",
        help="允许无效 JSON 以普通文本形式写出；默认遇到无效 JSON 时失败。",
    )
    parser.add_argument("--num-samples", type=int, default=3, help="预览样本数量。")
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    if args.input_csv:
        if not args.output_csv and not args.preview:
            raise ValueError(
                "使用 --input-csv 时必须提供 --output-csv，除非同时使用 --preview"
            )
        input_path = os.path.abspath(args.input_csv)
        output_path = (
            os.path.abspath(args.output_csv) if args.output_csv else input_path
        )
        cleaner = TargetTextCleaner(
            data_dir=args.data_dir,
            file_pairs=[(input_path, output_path)],
            target_column=args.target_column,
            allow_invalid_json=args.allow_invalid_json,
        )
        if args.preview:
            cleaner.preview_cleaning(input_path, num_samples=args.num_samples)
        else:
            if not cleaner.clean_all_files():
                raise SystemExit(1)
        return

    file_pairs = [
        (
            args.input_template.format(split=split),
            args.output_template.format(split=split),
        )
        for split in args.splits
    ]
    cleaner = TargetTextCleaner(
        data_dir=args.data_dir,
        file_pairs=file_pairs,
        target_column=args.target_column,
        allow_invalid_json=args.allow_invalid_json,
    )

    print("Target文本清理工具")
    print("=" * 30)

    if args.preview:
        for input_file, _output_file in file_pairs:
            cleaner.preview_cleaning(input_file, num_samples=args.num_samples)
    else:
        if not cleaner.clean_all_files():
            raise SystemExit(1)


if __name__ == "__main__":
    main()
