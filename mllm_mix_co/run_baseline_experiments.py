"""
Launch baseline comparison experiments for the Co-Attention model.

Example:
    python mllm_mix_co/run_baseline_experiments.py \
        --config ./mllm_mix_co/multimodal_qwen_co_config.yaml \
        --output_root ./outputs/baseline_comparison \
        --gpus 0

Remove --dry_run to execute the commands.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


EXPERIMENTS: Dict[str, List[str]] = {
    "proposed_co_attention": ["--baseline_type", "co_attention"],
    "simple_concat": ["--baseline_type", "concat"],
    "late_fusion": ["--baseline_type", "late_fusion"],
    "text_only": ["--baseline_type", "text_only"],
    "vision_only": [
        "--baseline_type",
        "co_attention",
        "--ablation_modality",
        "vision_only",
    ],
    "audio_only": [
        "--baseline_type",
        "co_attention",
        "--ablation_modality",
        "audio_only",
    ],
    "no_self_attention": ["--baseline_type", "co_attention", "--no_self_attention"],
    "no_cross_attention": ["--baseline_type", "co_attention", "--no_cross_attention"],
    "co_attention_layers_1": [
        "--baseline_type",
        "co_attention",
        "--co_attention_layers",
        "1",
    ],
    "co_attention_layers_3": [
        "--baseline_type",
        "co_attention",
        "--co_attention_layers",
        "3",
    ],
}


def build_command(
    config_path: str,
    output_root: Path,
    experiment_name: str,
    extra_args: List[str],
    gpus: str = "",
    single_gpu: bool = False,
) -> List[str]:
    command = [
        sys.executable,
        "-m",
        "mllm_mix_co.train_multimodal_qwen_co",
        "--config",
        config_path,
        "--output_dir",
        str(output_root / experiment_name),
    ]
    if gpus:
        command.extend(["--gpus", gpus])
    if single_gpu:
        command.append("--single-gpu")
    command.extend(extra_args)
    return command


def main():
    parser = argparse.ArgumentParser(description="Run baseline comparison experiments.")
    parser.add_argument("--config", required=True, help="Base YAML config path.")
    parser.add_argument(
        "--output_root",
        default="./outputs/baseline_comparison",
        help="Root directory for all runs.",
    )
    parser.add_argument(
        "--gpus", default="", help="GPU ids passed to training script, e.g. 0 or 0,1."
    )
    parser.add_argument(
        "--single-gpu", action="store_true", help="Force single-GPU mode in each run."
    )
    parser.add_argument(
        "--dry_run", action="store_true", help="Print commands without executing."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=sorted(EXPERIMENTS.keys()),
        default=list(EXPERIMENTS.keys()),
        help="Subset of experiments to run.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for experiment_name in args.experiments:
        command = build_command(
            config_path=args.config,
            output_root=output_root,
            experiment_name=experiment_name,
            extra_args=EXPERIMENTS[experiment_name],
            gpus=args.gpus,
            single_gpu=args.single_gpu,
        )
        print("\n" + "=" * 80)
        print(f"Experiment: {experiment_name}")
        print("Command:")
        print(" ".join(command))
        print("=" * 80)

        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
