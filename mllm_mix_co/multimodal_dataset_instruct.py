"""
多模态 Instruct 数据集
专门用于处理 Instruct-Tuning 格式的数据
支持视觉+音频+文本的指令跟随任务
"""

import os
import random
import ast
import json
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torchaudio
import torchaudio.functional as F
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoTokenizer


class MultiModalInstructDataset(Dataset):
    """多模态指令数据集"""

    def __init__(
        self,
        csv_file: str,
        image_data_dir: str,
        audio_data_dir: str,
        tokenizer_name: str,
        max_audio_length: int = 80000,  # 5秒@16kHz
        max_text_length: int = 512,
        image_size: Tuple[int, int] = (224, 224),
        augment_data: bool = False,
        use_json_template: bool = False,  # 新增：是否使用JSON模板模式
    ):
        """
        初始化多模态数据集 - External Modality-as-Prompt模式

        Args:
            csv_file: CSV文件路径，包含数据标注
            image_data_dir: 图像数据目录
            audio_data_dir: 音频数据目录
            tokenizer_name: 分词器名称（仅用于解码target）
            max_audio_length: 最大音频长度
            image_size: 图像尺寸
            augment_data: 是否使用数据增强
            use_json_template: 是否使用JSON模板模式
        """

        self.csv_file = csv_file
        self.image_data_dir = image_data_dir
        self.audio_data_dir = audio_data_dir
        self.max_audio_length = max_audio_length
        self.max_text_length = max_text_length
        self.use_json_template = use_json_template

        # 加载数据
        self.data = pd.read_csv(csv_file)

        # 初始化分词器（仅用于解码target）
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 图像预处理
        if augment_data:
            self.image_transform = transforms.Compose(
                [
                    transforms.Resize(image_size),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )
        else:
            self.image_transform = transforms.Compose(
                [
                    transforms.Resize(image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )

        print(f"加载了 {len(self.data)} 条指令数据")

    def __len__(self):
        return len(self.data)

    def encode_target(self, target_text: str) -> torch.Tensor:
        """
        编码目标文本

        Args:
            target_text: 目标文本

        Returns:
            target_ids: 目标文本的token ids
        """
        target_ids = self.tokenizer.encode(
            target_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        ).squeeze(0)

        return target_ids

    def is_json_data(self, text: str) -> bool:
        """
        检测文本是否为JSON格式

        Args:
            text: 输入文本

        Returns:
            bool: 是否为有效JSON格式
        """
        try:
            json.loads(text)
            return True
        except (json.JSONDecodeError, ValueError):
            return False

    def parse_json_data(self, json_text: str) -> Dict[str, Any]:
        """
        解析JSON文本为字典

        Args:
            json_text: JSON格式的文本

        Returns:
            Dict: 解析后的字典
        """
        try:
            return json.loads(json_text)
        except (json.JSONDecodeError, ValueError) as e:
            print(f"JSON解析失败: {e}")
            return {}

    def load_image(self, image_filename: str) -> torch.Tensor:
        """加载和预处理图像"""
        try:
            image_path = os.path.join(self.image_data_dir, image_filename)
            image = Image.open(image_path).convert("RGB")
            return self.image_transform(image)
        except Exception as e:
            print(f"图像加载失败 {image_filename}: {e}")
            # 返回零图像作为占位符
            return torch.zeros(3, *self.image_transform.transforms[0].size)

    def apply_audio_enhancements(
        self, waveform: torch.Tensor, sample_rate: int, enhance_config: List[int]
    ) -> torch.Tensor:
        """
        根据enhance_config应用音频增强

        Args:
            waveform: 音频波形 [samples]
            sample_rate: 采样率
            enhance_config: 长度为7的0/1列表，指示是否应用对应的增强

        Returns:
            增强后的音频波形
        """
        # print(enhance_config)

        # 1. 轻微语速变换（time-stretch）0.97–1.03（±3%）
        if enhance_config[0] == 1:
            stretch_factor = random.uniform(0.97, 1.03)
            try:
                # 使用phase vocoder进行时间拉伸
                # n_fft = 1024
                # hop_length = 256
                # 计算新的长度
                new_length = int(len(waveform) / stretch_factor)
                if new_length > 0:
                    # 简单的重采样实现时间拉伸效果
                    # indices = torch.linspace(0, len(waveform) - 1, new_length)
                    waveform = torch.nn.functional.interpolate(
                        waveform.unsqueeze(0).unsqueeze(0),
                        size=new_length,
                        mode="linear",
                        align_corners=True,
                    ).squeeze()
            except Exception as e:
                print(f"时间拉伸失败: {e}")

        # 2. IR 卷积RT60：0.2–0.6 s (简化实现：添加混响效果)
        if enhance_config[1] == 1:
            rt60 = random.uniform(0.2, 0.6)
            try:
                # 简化的混响实现：使用指数衰减的延迟
                delay_samples = int(sample_rate * 0.05)  # 50ms延迟
                decay_factor = 0.6
                if len(waveform) > delay_samples:
                    delayed = torch.zeros_like(waveform)
                    delayed[delay_samples:] = waveform[:-delay_samples] * rt60
                    waveform = waveform + delayed
            except Exception as e:
                print(f"混响添加失败: {e}")

        # 3. 增益 ±3 dB
        if enhance_config[2] == 1:
            gain_db = random.uniform(-3, 3)
            gain_linear = 10 ** (gain_db / 20)
            waveform = waveform * gain_linear

        # 4. SNR：20–30 dB (添加噪声)
        if enhance_config[3] == 1:
            snr_db = random.uniform(20, 30)
            try:
                # 计算信号功率
                signal_power = torch.mean(waveform**2)
                # 计算所需噪声功率
                noise_power = signal_power / (10 ** (snr_db / 10))
                # 生成白噪声
                noise = torch.randn_like(waveform) * torch.sqrt(noise_power)
                waveform = waveform + noise
            except Exception as e:
                print(f"添加噪声失败: {e}")

        # 5. 编解码与链路失真模拟 (16→8 kHz 再上采样 + Opus/AAC 低码率往返 + 麦克风频响模拟)
        if enhance_config[4] == 1:
            try:
                # 步骤1: 16→8 kHz 再上采样
                target_rate = 8000
                if sample_rate != target_rate:
                    # 降采样到8kHz然后重新上采样到原始采样率
                    downsampled = F.resample(
                        waveform.unsqueeze(0), sample_rate, target_rate
                    ).squeeze()
                    waveform = F.resample(
                        downsampled.unsqueeze(0), target_rate, sample_rate
                    ).squeeze()

                # 步骤2: Opus/AAC 低码率往返模拟
                # 模拟编解码损失：量化和添加编码噪声
                bits = 10  # 降低位深度模拟压缩
                max_val = 2 ** (bits - 1) - 1
                quantized = torch.round(waveform * max_val) / max_val
                # 添加轻微的编码噪声
                codec_noise = torch.randn_like(waveform) * 0.001
                waveform = quantized + codec_noise

                # 步骤3: 手机/行车记录仪麦克风频响模拟 (温和EQ, <±2dB)
                # 简化实现：应用温和的频率响应变化
                # 模拟近讲：轻微增强中频，远讲：轻微衰减高频
                # if random.choice([True, False]):  # 随机选择近讲或远讲
                #     # 近讲模拟：轻微增强中频 (1-3kHz)
                #     gain_factor = random.uniform(0.98, 1.02)  # ±2dB对应约0.98-1.02
                # else:
                #     # 远讲模拟：轻微衰减高频
                #     gain_factor = random.uniform(0.98, 1.02)
                gain_factor = random.uniform(0.98, 1.02)
                waveform = waveform * gain_factor

            except Exception as e:
                print(f"编解码与链路失真模拟失败: {e}")

        # 6. 频率遮挡宽度 ≤ 8 Mel bins、时间遮挡宽度 ≤ 20 帧
        if enhance_config[5] == 1:
            try:
                # 转换为梅尔频谱进行遮挡
                n_fft = 1024
                hop_length = 256
                n_mels = 80

                # 计算梅尔频谱
                mel_spectrogram = torchaudio.transforms.MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    n_mels=n_mels,
                )(waveform.unsqueeze(0))

                # 频率遮挡
                freq_mask_width = random.randint(1, 8)
                freq_start = random.randint(0, max(0, n_mels - freq_mask_width))
                mel_spectrogram[:, freq_start : freq_start + freq_mask_width, :] = 0

                # 时间遮挡
                time_mask_width = random.randint(1, min(20, mel_spectrogram.shape[2]))
                time_start = random.randint(
                    0, max(0, mel_spectrogram.shape[2] - time_mask_width)
                )
                mel_spectrogram[:, :, time_start : time_start + time_mask_width] = 0

                # 转换回波形 (简化：直接在时域添加遮挡效果)
                # 实际应用中需要inverse mel spectrogram，这里简化处理
                mask_start = random.randint(
                    0, max(0, len(waveform) - sample_rate // 10)
                )  # 100ms遮挡
                mask_length = min(sample_rate // 20, len(waveform) - mask_start)  # 50ms
                waveform[mask_start : mask_start + mask_length] *= (
                    0.1  # 降低音量而不是完全静音
                )

            except Exception as e:
                print(f"频谱遮挡失败: {e}")

        # 7. 句间插入 50–300 ms
        if enhance_config[6] == 1:
            try:
                pause_duration = random.uniform(0.05, 0.3)  # 50-300ms
                pause_samples = int(sample_rate * pause_duration)

                # 在音频中间插入静音段
                if len(waveform) > pause_samples:
                    insert_pos = len(waveform) // 2
                    silence = torch.zeros(pause_samples)
                    waveform = torch.cat(
                        [waveform[:insert_pos], silence, waveform[insert_pos:]]
                    )
            except Exception as e:
                print(f"插入静音失败: {e}")

        return waveform

    def load_audio(
        self, audio_filename: str, enhance_config: Optional[List[int]] = None
    ) -> torch.Tensor:
        """
        加载和预处理音频

        Args:
            audio_filename: 音频文件名
            enhance_config: 音频增强配置，长度8的0/1列表

        Returns:
            预处理后的音频张量
        """
        try:
            audio_path = os.path.join(self.audio_data_dir, audio_filename)
            waveform, sample_rate = torchaudio.load(audio_path)

            # 转换为单声道
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)

            # 重采样到16kHz
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                waveform = resampler(waveform)

            # 应用音频增强（在调整长度之前）
            waveform = waveform.squeeze()
            if enhance_config is not None and any(enhance_config):
                waveform = self.apply_audio_enhancements(
                    waveform, 16000, enhance_config
                )

            # 调整长度
            if len(waveform) > self.max_audio_length:
                waveform = waveform[: self.max_audio_length]
            else:
                # 填充到指定长度
                padding = self.max_audio_length - len(waveform)
                waveform = torch.nn.functional.pad(waveform, (0, padding))

            return waveform

        except Exception as e:
            print(f"音频加载失败 {audio_filename}: {e}")
            # 返回零音频作为占位符
            return torch.zeros(self.max_audio_length)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        获取单个样本 - 支持JSON模板和传统模式
        """
        row = self.data.iloc[idx]

        # 获取数据字段
        target_text = str(row.get("target", ""))
        image_filename = row.get("photo_filename", None)
        audio_filename = row.get("filename", None)

        # 检测数据格式并处理
        json_data = None
        if self.use_json_template:
            # JSON模板模式：检测target是否为JSON格式
            if self.is_json_data(target_text):
                json_data = self.parse_json_data(target_text)
            else:
                # 如果不是JSON但启用了JSON模板模式，尝试构造简单的JSON
                json_data = {"response": target_text}

        # 根据模式处理目标数据
        target_ids = None
        if not self.use_json_template or json_data is None:
            # 传统模式：编码目标文本
            target_ids = self.encode_target(target_text)

        # 读取音频增强配置
        audio_enhance_config = None
        if "audio_enhance" in row and pd.notna(row["audio_enhance"]):
            try:
                # 尝试解析audio_enhance字段（可能是字符串形式的列表）
                enhance_str = str(row["audio_enhance"]).strip()
                if enhance_str.startswith("[") and enhance_str.endswith("]"):
                    # 字符串形式的列表，如 "[0,1,0,1,0,1,0]"
                    audio_enhance_config = ast.literal_eval(enhance_str)
                else:
                    # 逗号分隔的字符串，如 "0,1,0,1,0,1,0"
                    audio_enhance_config = [
                        int(x.strip()) for x in enhance_str.split(",")
                    ]

                # 确保列表长度为8（7个增强技术 + 句间插入）
                if len(audio_enhance_config) < 8:
                    audio_enhance_config = audio_enhance_config + [0] * (
                        8 - len(audio_enhance_config)
                    )
                elif len(audio_enhance_config) > 8:
                    audio_enhance_config = audio_enhance_config[:8]

            except (ValueError, SyntaxError) as e:
                print(f"解析audio_enhance失败 {idx}: {e}, 使用默认配置")
                audio_enhance_config = [0] * 8

        # 加载多模态数据
        image = None
        audio = None

        if image_filename and pd.notna(image_filename):
            image = self.load_image(str(image_filename))
        else:
            raise ValueError(f"样本 {idx} 缺少图像数据")

        if audio_filename and pd.notna(audio_filename):
            audio = self.load_audio(str(audio_filename), audio_enhance_config)
        else:
            raise ValueError(f"样本 {idx} 缺少音频数据")

        # 根据模式返回不同格式的数据
        result = {
            "images": image,
            "audio_inputs": audio,
            "target_text": target_text,
            "image_filename": image_filename,
            "audio_filename": audio_filename,
        }

        if self.use_json_template and json_data is not None:
            # JSON模板模式
            result["json_data"] = json_data
        else:
            # 传统模式
            result["target_ids"] = target_ids

        return result


class MultiModalInstructCollator:
    """可调用的批处理函数，支持JSON模板和传统模式。"""

    def __init__(self, pad_token_id: int, use_json_template: bool = False):
        self.pad_token_id = pad_token_id
        self.use_json_template = use_json_template

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 分离共同的数据
        images = [item["images"] for item in batch]
        audio_inputs = [item["audio_inputs"] for item in batch]

        # 堆叠图像和音频数据
        images_batch = torch.stack(images)
        audio_batch = torch.stack(audio_inputs)

        result = {
            "images": images_batch,
            "audio_inputs": audio_batch,
            "batch_size": len(batch),
        }

        if self.use_json_template:
            # JSON模板模式：收集JSON数据
            json_data_list = []
            for item in batch:
                if "json_data" in item:
                    json_data_list.append(item["json_data"])
                else:
                    # 如果某个样本没有JSON数据，创建默认的
                    json_data_list.append({"response": item.get("target_text", "")})

            result["json_data_batch"] = json_data_list
        else:
            # 传统模式：处理target_ids
            target_ids = [item["target_ids"] for item in batch]

            # 使用指定的 pad_token_id 进行填充
            target_ids_padded = pad_sequence(
                target_ids, batch_first=True, padding_value=self.pad_token_id
            )

            result["target_ids"] = target_ids_padded

        return result
