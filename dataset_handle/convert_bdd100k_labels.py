#!/usr/bin/env python3
"""Convert an official BDD100K label list into one JSON file per image.

The rest of this repository consumes the legacy per-image structure with
``attributes`` and ``frames[0].objects``. Official detection labels are stored
as a list of frame dictionaries with a top-level ``labels`` field.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable

from tqdm import tqdm


CATEGORY_ALIASES = {
    "bike": "bicycle",
    "motor": "motorcycle",
    "traffic light": "traffic_light",
    "traffic sign": "traffic_sign",
}


def normalize_object(label: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy whose category names match the training code."""
    normalized = dict(label)
    category = str(normalized.get("category", ""))
    normalized["category"] = CATEGORY_ALIASES.get(category, category)
    return normalized


def convert_frames(
    frames: Iterable[Dict[str, Any]], output_dir: Path, overwrite: bool = False
) -> int:
    """Write official frame records as legacy-compatible per-image files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    for frame in tqdm(frames, desc="Converting BDD100K labels", unit="frame"):
        image_name = frame.get("name")
        if not image_name:
            raise ValueError("BDD100K frame is missing the required 'name' field")

        output_path = output_dir / f"{Path(image_name).stem}.json"
        if output_path.exists() and not overwrite:
            continue

        converted = {
            "name": image_name,
            "attributes": frame.get("attributes", {}),
            "frames": [
                {
                    "objects": [
                        normalize_object(label) for label in frame.get("labels", [])
                    ]
                }
            ],
        }
        output_path.write_text(
            json.dumps(converted, ensure_ascii=False), encoding="utf-8"
        )
        written += 1

    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将官方 BDD100K 检测标签转换为项目使用的逐图片 JSON 格式。"
    )
    parser.add_argument(
        "--input-json", required=True, help="det_train.json 或 det_val.json"
    )
    parser.add_argument("--output-dir", required=True, help="逐图片 JSON 输出目录")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的 JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_json)
    if not input_path.is_file():
        raise FileNotFoundError(f"BDD100K 标签文件不存在: {input_path}")

    frames = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(frames, list):
        raise ValueError("官方 BDD100K 检测标签应为 frame 对象列表")

    written = convert_frames(frames, Path(args.output_dir), overwrite=args.overwrite)
    print(f"转换完成，写入 {written:,} 个标签文件: {args.output_dir}")


if __name__ == "__main__":
    main()
