#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import argparse
import random
import re
import sys
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple


DEFAULT_SOURCE_DIR = None
DEFAULT_SEED = 42
DEFAULT_TRAIN_RATIO = 8.0
DEFAULT_VAL_RATIO = 1.0
DEFAULT_TEST_RATIO = 1.0


def get_script_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def find_audio_files(source_dir: str) -> List[str]:
    audio_paths: List[str] = []
    for root, _dirs, files in os.walk(source_dir):
        for name in files:
            lower = name.lower()
            if lower.endswith(".wav"):
                audio_paths.append(os.path.join(root, name))
    if not audio_paths:
        print(f"未在目录中找到音频文件：{source_dir}", file=sys.stderr)
        sys.exit(1)
    return audio_paths


def extract_speaker_id(filename: str) -> str:
    """
    从文件名中解析说话人ID。

    适配 CREMA-D 命名，例如：1001_DFA_ANG_XX.wav -> 说话人ID为 1001
    默认规则：取文件名第一个下划线 '_' 之前的部分，要求为纯数字。
    若不符合规则则报错，避免错误划分导致说话人混淆。
    """
    stem = os.path.basename(filename)
    # 去掉扩展名
    stem = os.path.splitext(stem)[0]

    # 优先使用常见规则：开头一段数字 + 下划线
    m = re.match(r"^(\d+)[_-].*", stem)
    if m:
        return m.group(1)

    # 回退：按 '_' 切分，取第一个段，要求纯数字
    first = stem.split("_")[0]
    if first.isdigit():
        return first

    raise ValueError(f"无法从文件名解析说话人ID：{os.path.basename(filename)}")


def group_files_by_speaker(audio_paths: List[str]) -> Dict[str, List[str]]:
    grouped: Dict[str, List[str]] = defaultdict(list)
    for path in audio_paths:
        speaker_id = extract_speaker_id(path)
        grouped[speaker_id].append(path)
    return grouped


def extract_emotion(filename: str) -> str:
    """
    从 CREMA-D 风格文件名中解析情感代码（如 ANG, DIS, FEA, HAP, NEU, SAD）。
    规则：文件名按 '_' 分割，第三段通常为情感代码；若不满足则尝试正则回退。
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    parts = stem.split("_")
    if len(parts) >= 3 and parts[2].isalpha():
        return parts[2].upper()
    m = re.search(r"_([A-Za-z]{3})_", stem)
    if m:
        return m.group(1).upper()
    raise ValueError(f"无法从文件名解析情感/心情：{os.path.basename(filename)}")


def split_speakers(
    speaker_ids: List[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    ratios_sum = train_ratio + val_ratio + test_ratio
    if ratios_sum <= 0:
        raise ValueError("比例之和必须大于0")

    random.Random(seed).shuffle(speaker_ids)

    num = len(speaker_ids)
    # 基于比例的下取整 + 余数分配，保证总数匹配且尽量贴合比例
    exact_train = num * train_ratio / ratios_sum
    exact_val = num * val_ratio / ratios_sum
    train_count = int(exact_train)
    val_count = int(exact_val)
    test_count = num - train_count - val_count

    # 确保每个集合尽可能非空（当说话人过少时允许为0）
    # 若余数较大，可向最大余数的集合补1
    remainders = [
        (exact_train - train_count, "train"),
        (exact_val - val_count, "val"),
        (0.0, "test"),
    ]
    remainders.sort(reverse=True)
    while train_count + val_count + test_count < num:
        target = remainders[0][1]
        if target == "train":
            train_count += 1
        elif target == "val":
            val_count += 1
        else:
            test_count += 1

    train_speakers = speaker_ids[:train_count]
    val_speakers = speaker_ids[train_count : train_count + val_count]
    test_speakers = speaker_ids[train_count + val_count :]

    return train_speakers, val_speakers, test_speakers


def main(
    source_dir: str,
    output_dir: str = None,
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    train_aug_repeats: int = 4,
    enhance_probabilities: List[float] = None,
) -> None:
    source_dir = os.path.abspath(source_dir)
    output_dir = os.path.abspath(output_dir or get_script_dir())
    os.makedirs(output_dir, exist_ok=True)

    if train_aug_repeats <= 0:
        raise ValueError("train_aug_repeats 必须大于0")

    if not os.path.isdir(source_dir):
        print(f"源目录不存在或不可访问：{source_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"源目录：{source_dir}")
    print(f"CSV输出目录：{output_dir}")

    audio_paths = find_audio_files(source_dir)

    # 使用 pandas 构建完整样本表
    records: List[Tuple[str, str, str]] = []
    for path in audio_paths:
        records.append(
            (os.path.basename(path), extract_speaker_id(path), extract_emotion(path))
        )
    df = pd.DataFrame(records, columns=["filename", "speaker_id", "emotion"])
    print(f"共解析到说话人数量：{df['speaker_id'].nunique()}")

    # 基于说话人无交叉划分（8:1:1），使用 pandas 随机抽样
    shuffled_speakers = (
        df["speaker_id"].drop_duplicates().sample(frac=1, random_state=seed)
    ).reset_index(drop=True)
    num_speakers = len(shuffled_speakers)
    ratios_sum = train_ratio + val_ratio + test_ratio
    if ratios_sum <= 0:
        raise ValueError("train/val/test 比例之和必须大于0")
    train_count = int(num_speakers * train_ratio / ratios_sum)
    val_count = int(num_speakers * val_ratio / ratios_sum)
    # 剩余全部给 test，避免整数下取整造成总数不齐
    test_count = num_speakers - train_count - val_count

    train_speakers = shuffled_speakers.iloc[:train_count]
    val_speakers = shuffled_speakers.iloc[train_count : train_count + val_count]
    test_speakers = shuffled_speakers.iloc[train_count + val_count :]

    print(
        "划分结果（按说话人）：train={}，val={}，test={}".format(
            len(train_speakers), len(val_speakers), len(test_speakers)
        )
    )

    df_train = df[df["speaker_id"].isin(train_speakers)]
    df_val = df[df["speaker_id"].isin(val_speakers)]
    df_test = df[df["speaker_id"].isin(test_speakers)]

    # 新增列 audio_enhance：
    # - val/test 默认值为 7 个 0
    # - train 先扩增为 4 倍：第一份默认值，其余三份按概率生成
    zeros_json = json.dumps([0, 0, 0, 0, 0, 0, 0])

    # 处理 val/test（默认全0）
    df_val = df_val.copy()
    df_val["audio_enhance"] = zeros_json
    df_test = df_test.copy()
    df_test["audio_enhance"] = zeros_json

    # 处理 train：四份
    enhance_probabilities = enhance_probabilities or [0.5, 0.6, 0.5, 0.8, 0.5, 0.5, 0.3]
    if len(enhance_probabilities) != 7:
        raise ValueError("enhance_probabilities 必须包含7个概率值")
    probs = pd.Series(enhance_probabilities, index=range(7), dtype=float)
    # 扩增并标记份索引
    df_train_rep = pd.concat(
        [df_train.assign(rep=i) for i in range(train_aug_repeats)], ignore_index=True
    )
    # 为每行准备7列增强位，初始全0
    enh_cols = [f"e{j}" for j in range(7)]
    mask_df = pd.DataFrame(0, index=df_train_rep.index, columns=enh_cols, dtype=int)
    # rep>=1 依据概率采样；对同一 filename 实时检测重复并重采样
    for rep_idx in range(1, train_aug_repeats):
        sel_idx = df_train_rep.index[df_train_rep["rep"] == rep_idx]
        if sel_idx.size == 0:
            continue
        rng = np.random.default_rng(seed + rep_idx)
        prob_vec = probs.to_numpy()
        for row_idx in sel_idx:
            fname = df_train_rep.at[row_idx, "filename"]
            prev_idx = df_train_rep.index[
                (df_train_rep["filename"] == fname) & (df_train_rep["rep"] < rep_idx)
            ]
            # 收集之前该 filename 已分配的掩码
            existing = set(
                tuple(x) for x in mask_df.loc[prev_idx, :].to_numpy().tolist()
            )
            # 采样直到不重复，最多尝试 20 次
            for _ in range(20):
                sampled = (rng.random(len(enh_cols)) < prob_vec).astype(int).tolist()
                if tuple(sampled) not in existing:
                    break
            mask_df.loc[row_idx, :] = sampled

    # 转为 JSON 字符串列
    df_train_rep["audio_enhance"] = mask_df.apply(
        lambda r: json.dumps(r.to_list()), axis=1
    )
    # rep==0 部分固定全0
    df_train_rep.loc[df_train_rep["rep"] == 0, "audio_enhance"] = zeros_json
    # 移除辅助列
    df_train = df_train_rep.drop(columns=["rep"]).reset_index(drop=True)

    # 检查是否存在相同的 (filename, audio_enhance) 组合
    dup_mask = df_train.duplicated(subset=["filename", "audio_enhance"], keep=False)
    if dup_mask.any():
        dup_filenames = df_train.loc[dup_mask, "filename"].unique()
        print(dup_filenames)
        print(
            f"存在相同的 filename+audio_enhance 组合，涉及 {len(dup_filenames)} 个文件名"
        )
    else:
        print("没有一样的filename+audio_enhance 组合")

    # 写出 CSV（包含 audio_enhance 列）
    df_train.to_csv(os.path.join(output_dir, "train_audio.csv"), index=False)
    df_val.to_csv(os.path.join(output_dir, "val_audio.csv"), index=False)
    df_test.to_csv(os.path.join(output_dir, "test_audio.csv"), index=False)

    print(
        "完成！CSV文件已生成：train={}条，val={}条，test={}条".format(
            len(df_train), len(df_val), len(df_test)
        )
    )


def merge_train_data():
    """
    将train_audio.csv和train_photo.csv合并，为每个音频记录随机匹配一个图片记录
    """
    # 设置随机种子以确保结果可重现
    np.random.seed(DEFAULT_SEED)

    # 读取数据文件
    script_dir = get_script_dir()
    train_audio_csv_path = os.path.join(script_dir, "train_audio.csv")
    train_photo_csv_path = os.path.join(script_dir, "train_photo.csv")

    print("正在读取数据文件...")
    train_audio_df = pd.read_csv(train_audio_csv_path)
    train_photo_df = pd.read_csv(train_photo_csv_path)

    print(f"train_audio.csv 记录数: {len(train_audio_df)}")
    print(f"train_photo.csv 记录数: {len(train_photo_df)}")

    # 打乱train_photo.csv
    train_photo_df_shuffled = train_photo_df.sample(
        frac=1, random_state=DEFAULT_SEED
    ).reset_index(drop=True)
    print("已打乱train_photo.csv")

    # 为每个train记录随机匹配一个photo记录
    # 如果photo记录不够，就重复使用
    photo_count = len(train_photo_df_shuffled)
    train_count = len(train_audio_df)

    # 创建索引映射，如果需要的话重复photo数据
    if train_count > photo_count:
        # 需要重复photo数据
        repeat_times = (train_count // photo_count) + 1
        photo_indices = np.tile(range(photo_count), repeat_times)[:train_count]
        print(f"photo记录不够，将重复使用，重复倍数: {repeat_times}")
    else:
        # photo记录足够，随机选择
        photo_indices = np.random.choice(photo_count, train_count, replace=False)

    # 重新排列photo_indices以确保随机性
    np.random.shuffle(photo_indices)

    # 选择对应的photo记录
    selected_photos = train_photo_df_shuffled.iloc[photo_indices].reset_index(drop=True)

    # 合并数据
    train_total_df = pd.concat(
        [train_audio_df.reset_index(drop=True), selected_photos], axis=1
    )

    # 保存结果
    output_path = os.path.join(script_dir, "train_total.csv")
    train_total_df.to_csv(output_path, index=False)

    print(f"合并完成！生成文件: {output_path}")
    print(f"合并后记录数: {len(train_total_df)}")
    print(f"合并后列名: {list(train_total_df.columns)}")

    # 显示前几行作为示例
    print("\n前5行示例:")
    print(train_total_df.head())

    return train_total_df


def merge_data_generic(
    dataset_type: str,
    data_dir: str = None,
    output_dir: str = None,
    seed: int = DEFAULT_SEED,
    train_audio_repeats: int = 1,
):
    # 设置随机种子以确保结果可重现
    np.random.seed(seed)

    # 读取数据文件
    data_dir = os.path.abspath(data_dir or get_script_dir())
    output_dir = os.path.abspath(output_dir or data_dir)
    os.makedirs(output_dir, exist_ok=True)
    audio_csv_path = os.path.join(data_dir, f"{dataset_type}_audio.csv")
    photo_csv_path = os.path.join(data_dir, f"{dataset_type}_photo.csv")

    print(f"正在读取{dataset_type}数据文件...")
    audio_df = pd.read_csv(audio_csv_path)
    photo_df = pd.read_csv(photo_csv_path)

    print(f"{dataset_type}_audio.csv 记录数: {len(audio_df)}")
    print(f"{dataset_type}_photo.csv 记录数: {len(photo_df)}")

    # 如果是训练数据集，将audio_df复制三遍并打乱顺序
    if dataset_type == "train" and train_audio_repeats > 1:
        audio_df = pd.concat([audio_df] * train_audio_repeats, ignore_index=True)
        # 打乱顺序
        audio_df = audio_df.sample(frac=1, random_state=seed).reset_index(drop=True)
        print(
            f"已将训练数据复制 {train_audio_repeats} 遍并打乱，新记录数: {len(audio_df)}"
        )

    # 打乱photo.csv
    photo_df_shuffled = photo_df.sample(frac=1, random_state=seed).reset_index(
        drop=True
    )
    print(f"已打乱{dataset_type}_photo.csv")

    # 为每个audio记录随机匹配一个photo记录
    photo_count = len(photo_df_shuffled)
    audio_count = len(audio_df)

    # 创建索引映射，如果需要的话重复photo数据
    if audio_count > photo_count:
        # 第一轮按顺序匹配
        first_round_indices = np.arange(photo_count)
        # 剩余的随机选择
        remaining_count = audio_count - photo_count
        remaining_indices = np.random.choice(photo_count, remaining_count, replace=True)
        photo_indices = np.concatenate([first_round_indices, remaining_indices])
        print(f"photo记录不够，第一轮顺序匹配后，剩余的随机匹配")
    else:
        # photo记录足够，随机选择
        photo_indices = np.random.choice(photo_count, audio_count, replace=False)

    # 重新排列photo_indices以确保随机性
    np.random.shuffle(photo_indices)

    # 选择对应的photo记录
    selected_photos = photo_df_shuffled.iloc[photo_indices].reset_index(drop=True)

    # 合并数据
    total_df = pd.concat([audio_df.reset_index(drop=True), selected_photos], axis=1)

    # 保存结果
    output_path = os.path.join(output_dir, f"{dataset_type}_total.csv")
    total_df.to_csv(output_path, index=False)

    print(f"合并完成！生成文件: {output_path}")
    print(f"合并后记录数: {len(total_df)}")
    print(f"合并后列名: {list(total_df.columns)}")

    return total_df


def parse_probability_list(value: str) -> List[float]:
    probs = [float(item.strip()) for item in value.split(",") if item.strip()]
    if len(probs) != 7:
        raise argparse.ArgumentTypeError("必须提供7个逗号分隔的概率值")
    if any(prob < 0 or prob > 1 for prob in probs):
        raise argparse.ArgumentTypeError("概率值必须在 [0, 1] 范围内")
    return probs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="音频数据划分与音频/图像 CSV 合并脚本。"
    )
    parser.add_argument(
        "--mode",
        choices=["split-audio", "merge", "all"],
        default="merge",
        help="处理阶段：split-audio 生成 *_audio.csv；merge 合并 *_audio.csv 和 *_photo.csv；all 依次执行两者。",
    )
    parser.add_argument(
        "--source-dir",
        default=DEFAULT_SOURCE_DIR,
        help="CREMA-D AudioWAV 目录，split-audio/all 模式必须提供。",
    )
    parser.add_argument(
        "--data-dir",
        default=get_script_dir(),
        help="读取 *_audio.csv 和 *_photo.csv 的目录，merge 使用。",
    )
    parser.add_argument(
        "--output-dir", default=get_script_dir(), help="输出 CSV 目录。"
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="merge 要处理的 split。",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子。")
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help="音频 train 划分比例。",
    )
    parser.add_argument(
        "--val-ratio", type=float, default=DEFAULT_VAL_RATIO, help="音频 val 划分比例。"
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=DEFAULT_TEST_RATIO,
        help="音频 test 划分比例。",
    )
    parser.add_argument(
        "--train-aug-repeats",
        type=int,
        default=4,
        help="split-audio 中训练音频增强扩增份数。",
    )
    parser.add_argument(
        "--enhance-probabilities",
        type=parse_probability_list,
        default=None,
        help="7个逗号分隔的音频增强概率，例如 0.5,0.6,0.5,0.8,0.5,0.5,0.3。",
    )
    parser.add_argument(
        "--train-audio-repeats",
        type=int,
        default=1,
        help="merge 中训练音频额外重复倍数，默认不重复。",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode in {"split-audio", "all"}:
        if not args.source_dir:
            raise ValueError(
                "split-audio/all 模式必须通过 --source-dir 指定 CREMA-D AudioWAV 目录"
            )
        print("=== 开始生成音频 CSV ===")
        main(
            source_dir=args.source_dir,
            output_dir=args.output_dir,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            train_aug_repeats=args.train_aug_repeats,
            enhance_probabilities=args.enhance_probabilities,
        )

    if args.mode in {"merge", "all"}:
        print("=== 开始合并数据 ===")
        merge_data_dir = args.output_dir if args.mode == "all" else args.data_dir
        for split in args.splits:
            print(f"\n=== 开始合并 {split} 数据 ===")
            merge_data_generic(
                split,
                data_dir=merge_data_dir,
                output_dir=args.output_dir,
                seed=args.seed,
                train_audio_repeats=args.train_audio_repeats,
            )

    print("\n=== 处理完成 ===")
