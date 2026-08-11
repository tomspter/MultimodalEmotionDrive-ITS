"""
多模态Qwen Co-Attention推理脚本
支持图像+音频的指令跟随任务推理

CUDA_VISIBLE_DEVICES=1 python -m mllm_mix_co.inference_multimodal_qwen_co \
    --model_path ./outputs/multimodal_qwen_co_attention/latest.pth \
    --mode single \
    --config_path ./mllm_mix_co/multimodal_qwen_co_config.yaml \
    --image_path ./data/bdd100k/images/100k/test/example.jpg \
    --audio_path ./data/CREMA-D/AudioWAV/example.wav


CUDA_VISIBLE_DEVICES=0 python -m mllm_mix_co.inference_multimodal_qwen_co \
    --model_path ./outputs/baseline_comparison/late_fusion/best_model.pth \
    --mode batch \
    --batch_size 128 \
    --config_path ./mllm_mix_co/multimodal_qwen_co_config.yaml \
    --input_file ./work_data/test_total_target_v2_json.csv \
    --output_file ./results/test_with_response_late_fusion.csv \
    --template_keys tip driver_emotion emotion_reflected safety_risk_mentioned risk_factors tone_style \
    --use_json_template

CUDA_VISIBLE_DEVICES=0 python -m mllm_mix_co.eval \
  --csv_file ./results/test_with_response_late_fusion.csv \
  --output_dir ./results/evaluation_results_late_fusion \
  --bert_batch_size 128
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, List

import pandas as pd
import torch
import torchaudio
import yaml
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from mllm_mix_co.multimodal_qwen_co import MultiModalQwenCoAttention

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class MultiModalCoAttentionInference:
    """多模态Co-Attention推理器"""

    def __init__(
        self,
        model_path: str,
        config_path: Optional[str] = None,
        test_image_dir: Optional[str] = None,
        test_audio_dir: Optional[str] = None,
    ):
        """
        初始化推理器

        Args:
            model_path: 训练好的模型检查点路径
            config_path: 配置文件路径（可选）
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 加载配置
        self.config = self._load_config(config_path)
        data_config = self.config.get("data", {})
        self.test_image_dir = test_image_dir or data_config.get("test_image_dir")
        self.test_audio_dir = test_audio_dir or data_config.get(
            "test_audio_dir", data_config.get("val_audio_dir")
        )

        # 初始化模型
        self.model = self._load_model(model_path)

        # print(f"self.model.config.pad_token_id{self.model.config.pad_token_id}")

        # 初始化图像预处理
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        logger.info(f"多模态Co-Attention推理器初始化完成，使用设备: {self.device}")

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """加载配置文件"""
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return config

    @staticmethod
    def _load_special_token_embeddings(
        model: MultiModalQwenCoAttention, checkpoint: Dict[str, Any]
    ):
        """恢复trainable-only checkpoint中单独保存的<FILL> token embedding。"""
        special_embeddings = checkpoint.get("special_token_embeddings")
        if not special_embeddings:
            return

        token_id = getattr(model, "fill_token_id", None)
        if token_id is None:
            return

        with torch.no_grad():
            input_embeddings = model.qwen_model.get_input_embeddings()
            if input_embeddings is not None and "input" in special_embeddings:
                input_embeddings.weight[token_id].copy_(
                    special_embeddings["input"].to(
                        device=input_embeddings.weight.device,
                        dtype=input_embeddings.weight.dtype,
                    )
                )

            output_embeddings = model.qwen_model.get_output_embeddings()
            if output_embeddings is not None and "output" in special_embeddings:
                output_embeddings.weight[token_id].copy_(
                    special_embeddings["output"].to(
                        device=output_embeddings.weight.device,
                        dtype=output_embeddings.weight.dtype,
                    )
                )

    def _load_model(self, model_path: str) -> MultiModalQwenCoAttention:
        """加载训练好的模型"""
        logger.info(f"加载模型检查点: {model_path}")

        # 先把 checkpoint 读进来，优先使用其中内嵌的 config（含消融标志）
        # 这样无论训练时用了什么消融参数，推理时都能自动还原相同的模型结构
        checkpoint = torch.load(model_path, map_location="cpu")
        ckpt_model_config = checkpoint.get("config", {}).get("model", {})

        # 以 checkpoint 内嵌 config 为准，缺失项回退到外部 yaml config
        def _get(key, fallback=None):
            if key in ckpt_model_config:
                return ckpt_model_config[key]
            if fallback is not None:
                return fallback
            return self.config["model"][key]

        # 打印消融配置，便于确认推理时使用的结构与训练完全一致
        ablation_info = {
            "baseline_type": _get("baseline_type", "co_attention"),
            "ablation_modality": _get("ablation_modality", "both"),
            "use_self_attention": _get("use_self_attention", True),
            "use_cross_attention": _get("use_cross_attention", True),
            "co_attention_layers": _get(
                "co_attention_layers", self.config["model"].get("co_attention_layers")
            ),
            "co_attention_heads": _get(
                "co_attention_heads", self.config["model"].get("co_attention_heads")
            ),
            "co_attention_hidden_dim": _get(
                "co_attention_hidden_dim",
                self.config["model"].get("co_attention_hidden_dim"),
            ),
            "multimodal_tokens": _get(
                "multimodal_tokens", self.config["model"].get("multimodal_tokens")
            ),
        }
        logger.info("从 checkpoint 还原的消融配置: %s", ablation_info)

        # 初始化模型（结构与训练时完全一致）
        model = MultiModalQwenCoAttention(
            vit_model_path=self.config["model"]["vit_model_path"],
            wav2vec2_model_path=self.config["model"]["wav2vec2_model_path"],
            qwen_model_name=self.config["model"]["qwen_model_name"],
            qwen_device_map=_get("qwen_device_map", None),
            use_lora=self.config["model"]["use_lora"],
            lora_rank=self.config["model"]["lora_rank"],
            lora_alpha=self.config["model"]["lora_alpha"],
            lora_dropout=self.config["model"]["lora_dropout"],
            multimodal_tokens=_get("multimodal_tokens"),
            vision_feature_dim=_get("vision_feature_dim"),
            audio_feature_dim=_get("audio_feature_dim"),
            co_attention_hidden_dim=_get("co_attention_hidden_dim"),
            co_attention_heads=_get("co_attention_heads"),
            co_attention_layers=_get("co_attention_layers"),
            max_sequence_length=_get("max_sequence_length"),
            enable_length_warning=_get("enable_length_warning", True),
            baseline_type=_get("baseline_type", "co_attention"),
            # 消融实验参数：自动从 checkpoint 还原
            ablation_modality=_get("ablation_modality", "both"),
            use_self_attention=_get("use_self_attention", True),
            use_cross_attention=_get("use_cross_attention", True),
        )

        checkpoint_type = checkpoint.get("checkpoint_type", "full")
        if "model_state_dict" in checkpoint:
            load_result = model.load_state_dict(
                checkpoint["model_state_dict"], strict=(checkpoint_type == "full")
            )
            if checkpoint_type != "full":
                logger.info(
                    "Loaded trainable-only checkpoint: missing=%d, unexpected=%d",
                    len(load_result.missing_keys),
                    len(load_result.unexpected_keys),
                )
            self._load_special_token_embeddings(model, checkpoint)
        else:
            model.load_state_dict(checkpoint, strict=True)

        model = model.to(self.device)
        model.eval()

        logger.info("模型加载完成")
        return model

    def load_image(self, image_path: str) -> torch.Tensor:
        """
        加载和预处理图像

        Args:
            image_path: 图像文件路径

        Returns:
            processed_image: 预处理后的图像张量 [1, 3, H, W]
        """
        try:
            image = Image.open(image_path).convert("RGB")
            processed_image = self.image_transform(image)
            return processed_image.unsqueeze(0)  # 添加batch维度
        except Exception as e:
            logger.error(f"图像加载失败 {image_path}: {e}")
            raise

    def load_audio(self, audio_path: str, max_length: int = 80000) -> torch.Tensor:
        """
        加载和预处理音频

        Args:
            audio_path: 音频文件路径
            max_length: 最大音频长度

        Returns:
            processed_audio: 预处理后的音频张量 [1, max_length]
        """
        try:
            waveform, sample_rate = torchaudio.load(audio_path)

            # 转换为单声道
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)

            # 重采样到16kHz
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                waveform = resampler(waveform)

            # 调整长度
            waveform = waveform.squeeze()
            if len(waveform) > max_length:
                waveform = waveform[:max_length]
            else:
                # 填充到指定长度
                padding = max_length - len(waveform)
                waveform = torch.nn.functional.pad(waveform, (0, padding))

            return waveform.unsqueeze(0)  # 添加batch维度

        except Exception as e:
            logger.error(f"音频加载失败 {audio_path}: {e}")
            raise

    def generate_response(
        self,
        image_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        json_template: Optional[Dict] = None,
        template_keys: Optional[List[str]] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        **generation_kwargs,
    ) -> str:

        images = self.load_image(image_path).to(self.device)
        # logger.info(f"已加载图像: {image_path}")

        audio_inputs = self.load_audio(audio_path).to(self.device)
        # logger.info(f"已加载音频: {audio_path}")

        with torch.inference_mode():
            if template_keys is not None:
                # 使用JSON模板生成
                response = self.model.generate_with_template(
                    images=images,
                    audio_inputs=audio_inputs,
                    template_keys=template_keys,
                    max_new_tokens=max_new_tokens,
                    **generation_kwargs,
                )
            elif json_template is not None:
                # 使用提供的JSON模板生成
                response = self.model.generate_multimodal_response(
                    images=images,
                    audio_inputs=audio_inputs,
                    json_template=json_template,
                    max_new_tokens=max_new_tokens,
                    **generation_kwargs,
                )
            else:
                # 传统生成模式
                response = self.model.generate_multimodal_response(
                    images=images,
                    audio_inputs=audio_inputs,
                    max_new_tokens=max_new_tokens,
                    **generation_kwargs,
                )

        return response

    def batch_inference(
        self,
        input_data: List[Dict[str, Any]],
        output_file: Optional[str] = None,
        batch_size: int = 4,
        template_keys: Optional[List[str]] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        do_sample: Optional[bool] = None,
        **generation_kwargs,
    ) -> List[Dict[str, Any]]:
        """
        批量推理 - 修改原始数据并添加响应字段

        Args:
            input_data: 输入数据列表，每个元素包含user_message, image_path, audio_path等
            output_file: 输出文件路径（可选）

        Returns:
            results: 修改后的原始数据列表（包含新增字段）
        """
        inference_config = self.config.get("inference", {})
        max_new_tokens = (
            max_new_tokens
            if max_new_tokens is not None
            else inference_config.get("max_new_tokens", 256)
        )
        temperature = (
            temperature
            if temperature is not None
            else inference_config.get("temperature", 0.0)
        )
        top_p = top_p if top_p is not None else inference_config.get("top_p", 1.0)
        do_sample = (
            do_sample
            if do_sample is not None
            else inference_config.get("do_sample", False)
        )

        generation_params = {
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": do_sample,
            **generation_kwargs,
        }
        for key in ["repetition_penalty", "top_k", "no_repeat_ngram_size"]:
            if key in inference_config and key not in generation_params:
                generation_params[key] = inference_config[key]

        total_generation_time = 0.0
        total_generated_tokens = 0
        total_generated_samples = 0

        for start_idx in tqdm(
            range(0, len(input_data), batch_size),
            total=(len(input_data) + batch_size - 1) // batch_size,
            desc="Processing Batches",
        ):
            batch_rows = input_data[start_idx : start_idx + batch_size]
            try:
                images = []
                audio_inputs = []
                for row in batch_rows:
                    image_path = row.get("image_path")
                    if not image_path:
                        if not self.test_image_dir or not row.get("photo_filename"):
                            raise ValueError(
                                "批量数据必须提供 image_path，或同时提供 test_image_dir 和 photo_filename"
                            )
                        image_path = str(
                            Path(self.test_image_dir) / str(row["photo_filename"])
                        )

                    audio_path = row.get("audio_path")
                    if not audio_path:
                        if not self.test_audio_dir or not row.get("filename"):
                            raise ValueError(
                                "批量数据必须提供 audio_path，或同时提供 test_audio_dir 和 filename"
                            )
                        audio_path = str(
                            Path(self.test_audio_dir) / str(row["filename"])
                        )
                    images.append(self.load_image(image_path).squeeze(0))
                    audio_inputs.append(self.load_audio(audio_path).squeeze(0))

                images_tensor = torch.stack(images).to(self.device)
                audio_tensor = torch.stack(audio_inputs).to(self.device)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                generation_start = time.perf_counter()

                with torch.inference_mode():
                    if template_keys is not None:
                        responses = self.model.generate_with_template_batch(
                            images=images_tensor,
                            audio_inputs=audio_tensor,
                            template_keys=template_keys,
                            max_new_tokens=max_new_tokens,
                            **generation_params,
                        )
                    else:
                        responses = self.model.generate_multimodal_responses(
                            images=images_tensor,
                            audio_inputs=audio_tensor,
                            max_new_tokens=max_new_tokens,
                            **generation_params,
                        )

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                generation_time = time.perf_counter() - generation_start
                total_generation_time += generation_time
                total_generated_samples += len(batch_rows)

                for row, response in zip(batch_rows, responses):
                    response_text = (
                        json.dumps(response, ensure_ascii=False)
                        if isinstance(response, dict)
                        else str(response)
                    )
                    total_generated_tokens += len(
                        self.model.tokenizer.encode(
                            response_text, add_special_tokens=False
                        )
                    )
                    row["response"] = response_text
                    row["success"] = True

            except Exception as e:
                logger.error(
                    f"批次 {start_idx}-{start_idx + len(batch_rows) - 1} 处理失败: {e}"
                )
                for row in batch_rows:
                    row["response"] = None
                    row["error"] = str(e)
                    row["success"] = False

        # 保存包含原始字段和新增字段的结果
        if output_file:
            # 保持原始数据的所有列，并包含新增的response列
            Path(output_file).parent.mkdir(parents=True, exist_ok=True)
            updated_df = pd.DataFrame(input_data)
            updated_df.to_csv(output_file, index=False, encoding="utf-8-sig")
            logger.info(f"批量推理结果已保存到: {output_file}")

        if total_generation_time > 0 and total_generated_samples > 0:
            fps = total_generated_samples / total_generation_time
            tokens_per_second = total_generated_tokens / total_generation_time
            logger.info(
                "推理速度统计: samples=%d, generation_time=%.2fs, FPS(samples/s)=%.2f, Tokens/s=%.2f, avg_tokens/sample=%.2f",
                total_generated_samples,
                total_generation_time,
                fps,
                tokens_per_second,
                total_generated_tokens / total_generated_samples,
            )

        return input_data


def main():
    parser = argparse.ArgumentParser(description="多模态Qwen Co-Attention推理")
    parser.add_argument(
        "--model_path", type=str, required=True, help="训练好的模型检查点路径"
    )
    parser.add_argument("--config_path", type=str, required=True, help="配置文件路径")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["single", "batch"],
        default="single",
        help="推理模式",
    )

    # 单样本推理参数
    # parser.add_argument('--user_message', type=str, help='用户输入消息')
    parser.add_argument("--image_path", type=str, help="图像文件路径")
    parser.add_argument("--audio_path", type=str, help="音频文件路径")
    parser.add_argument("--system_message", type=str, help="系统消息")

    # 批量推理参数
    parser.add_argument("--input_file", type=str, help="批量推理输入文件（JSON格式）")
    parser.add_argument("--output_file", type=str, help="批量推理输出文件")
    parser.add_argument("--batch_size", type=int, default=4, help="批量推理batch size")
    parser.add_argument(
        "--test_image_dir", type=str, default=None, help="批量推理图像目录"
    )
    parser.add_argument(
        "--test_audio_dir", type=str, default=None, help="批量推理音频目录"
    )

    # 生成参数
    parser.add_argument(
        "--max_new_tokens", type=int, default=512, help="最大生成token数"
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="生成温度")
    parser.add_argument("--top_p", type=float, default=1.0, help="nucleus采样参数")

    # JSON模板参数
    parser.add_argument(
        "--template_keys",
        type=str,
        nargs="+",
        help="JSON模板键列表，例如 --template_keys tip driver_emotion emotion_reflected",
    )
    parser.add_argument(
        "--use_json_template", action="store_true", help="是否使用JSON模板模式"
    )
    # parser.add_argument('--device', type=str, default='auto', help='计算设备')

    args = parser.parse_args()

    # 初始化推理器
    inference = MultiModalCoAttentionInference(
        model_path=args.model_path,
        config_path=args.config_path,
        test_image_dir=args.test_image_dir,
        test_audio_dir=args.test_audio_dir,
    )

    if args.mode == "single":
        # 单样本推理
        logger.info("开始单样本推理...")
        print(f"outside temperature:{args.temperature}")

        images = inference.load_image(args.image_path).to(inference.device)
        audio_inputs = inference.load_audio(args.audio_path).to(inference.device)

        if args.use_json_template and args.template_keys:
            # JSON模板推理模式
            response = inference.model.generate_with_template(
                images=images,
                audio_inputs=audio_inputs,
                template_keys=args.template_keys,
                max_new_tokens=args.max_new_tokens,
            )
        else:
            # 传统推理模式
            response = inference.model.generate_multimodal_response(
                images=images,
                audio_inputs=audio_inputs,
                max_new_tokens=args.max_new_tokens,
                # temperature=args.temperature,
                # top_p=args.top_p
            )

        print("\n" + "=" * 50)
        if args.image_path:
            print("图像路径:", args.image_path)
        if args.audio_path:
            print("音频路径:", args.audio_path)
        print("模型输出:", response)
        print("=" * 50)

    elif args.mode == "batch":
        if not args.input_file:
            logger.error("批量推理模式需要提供 --input_file 参数")
            return

        # 加载输入数据
        input_data = pd.read_csv(args.input_file).to_dict(orient="records")

        logger.info(f"开始批量推理，共 {len(input_data)} 个样本")

        results = inference.batch_inference(
            input_data=input_data,
            output_file=args.output_file,
            batch_size=args.batch_size,
            template_keys=args.template_keys if args.use_json_template else None,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=False if args.temperature == 0 else None,
        )

        # 统计结果
        success_count = sum(1 for r in results if r["success"])
        logger.info(f"批量推理完成，成功: {success_count}/{len(results)}")


if __name__ == "__main__":
    main()
