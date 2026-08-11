"""
基于 Qwen3-8B的多模态模型
集成 Co-Attention 融合层，支持 LoRA Instruct-Tuning
使用冻结的 ViT + Wav2Vec2 特征提取器
"""

from typing import Dict, Tuple, Optional
import json

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Model,
)

from mllm_mix_co.baseline_fusion import (
    LateFusionProjector,
    SimpleConcatProjector,
    TextOnlyPromptProjector,
)
from mllm_mix_co.co_attention import MultiModalCoAttentionProjector
from mllm_vit.vit_multitask import MultiTaskViT


class FeatureExtractor(nn.Module):
    """特征提取器 - 包含ViT和Wav2Vec2编码器"""

    def __init__(
        self,
        vit_model_path,
        wav2vec2_model_path="superb/wav2vec2-base-superb-er",
        vision_feature_dim=768,
        audio_feature_dim=1024,
    ):
        super().__init__()

        # 加载ViT
        checkpoint = torch.load(vit_model_path, map_location="cpu")
        self.vision_encoder = MultiTaskViT(
            model_name="google/vit-base-patch16-224",
            num_scene_classes=7,
            num_weather_classes=7,
            num_timeofday_classes=4,
            num_object_classes=10,
        )
        if "model_state_dict" in checkpoint:
            self.vision_encoder.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.vision_encoder.load_state_dict(checkpoint)

        # 加载Wav2Vec2 (默认使用superb/wav2vec2-base-superb-er)
        self.audio_encoder = Wav2Vec2Model.from_pretrained(wav2vec2_model_path)
        self.audio_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            wav2vec2_model_path
        )

        # 冻结所有参数，只用于特征提取
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        for param in self.audio_encoder.parameters():
            param.requires_grad = False

        self.vision_feature_dim = vision_feature_dim
        self.audio_feature_dim = audio_feature_dim

    def extract_vision_features(self, images: torch.Tensor) -> torch.Tensor:
        """
        提取视觉特征

        Args:
            images: [batch_size, 3, height, width]

        Returns:
            visual_feats: [batch_size, N_v, D_v]
        """
        with torch.no_grad():
            if hasattr(self.vision_encoder, "backbone"):
                # 如果是MultiTaskViT
                outputs = self.vision_encoder.backbone(pixel_values=images)
                # 获取patch embeddings（去除CLS token）
                visual_feats = outputs.last_hidden_state[:, 1:, :]  # [B, N_v, D_v]
            else:
                # 如果是标准ViT
                outputs = self.vision_encoder(pixel_values=images)
                visual_feats = outputs.last_hidden_state[:, 1:, :]  # [B, N_v, D_v]

        return visual_feats.to(dtype=torch.bfloat16)

    def extract_audio_features(self, audio_inputs: torch.Tensor) -> torch.Tensor:
        """
        提取音频特征

        Args:
            audio_inputs: [batch_size, audio_length]

        Returns:
            audio_feats: [batch_size, T_a, D_a]
        """
        with torch.no_grad():
            outputs = self.audio_encoder(input_values=audio_inputs)
            # Wav2Vec2Model的输出是last_hidden_state
            audio_feats = outputs.last_hidden_state  # [B, T_a, D_a]

        # 确保输出数据类型与主模型一致
        return audio_feats.to(dtype=torch.bfloat16)

    def forward(self, images=None, audio_inputs=None) -> Dict[str, torch.Tensor]:
        """前向传播"""
        if images is None or audio_inputs is None:
            raise ValueError("*****images or audio is none*****")

        return {
            "visual_feats": self.extract_vision_features(images),
            "audio_feats": self.extract_audio_features(audio_inputs),
        }


class MultiModalQwenCoAttention(nn.Module):
    """基于 Qwen3-8B 的多模态模型，使用 Co-Attention 融合"""

    def __init__(
        self,
        vit_model_path: str,
        wav2vec2_model_path: str = "superb/wav2vec2-base-superb-er",
        qwen_model_name: str = "Qwen/Qwen3-8B",
        qwen_device_map: Optional[str] = None,
        use_lora: bool = True,
        lora_rank: int = 64,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        multimodal_tokens: int = 32,  # 多模态融合后的token数量
        vision_feature_dim: int = 768,
        audio_feature_dim: int = 1024,
        co_attention_hidden_dim: int = 512,
        co_attention_heads: int = 8,
        co_attention_layers: int = 2,
        max_sequence_length: int = 32768,
        enable_length_warning: bool = True,
        baseline_type: str = "co_attention",
        # ── 消融实验参数 ───────────────────────────────────────────────
        ablation_modality: str = "both",  # "both" | "vision_only" | "audio_only"
        use_self_attention: bool = True,  # 是否使用模态内自注意力
        use_cross_attention: bool = True,  # 是否使用跨模态交叉注意力
    ):
        super().__init__()

        assert ablation_modality in ("both", "vision_only", "audio_only"), (
            f"ablation_modality must be 'both', 'vision_only', or 'audio_only', got '{ablation_modality}'"
        )
        assert baseline_type in (
            "co_attention",
            "concat",
            "late_fusion",
            "text_only",
        ), "baseline_type must be one of: co_attention, concat, late_fusion, text_only"

        self.ablation_modality = ablation_modality
        self.baseline_type = baseline_type
        self.vision_feature_dim = vision_feature_dim
        self.audio_feature_dim = audio_feature_dim

        # 加载Qwen tokenizer和模型
        self.tokenizer = AutoTokenizer.from_pretrained(
            qwen_model_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        qwen_load_kwargs = {
            "torch_dtype": torch.bfloat16,
        }
        if qwen_device_map is not None:
            qwen_load_kwargs["device_map"] = qwen_device_map

        self.qwen_model = AutoModelForCausalLM.from_pretrained(
            qwen_model_name,
            **qwen_load_kwargs,
        )

        if self.qwen_model.config.pad_token_id is None:
            self.qwen_model.config.pad_token_id = self.tokenizer.pad_token_id

        # 添加特殊token <FILL> 到tokenizer和模型（在LoRA之前）
        fill_token = "<FILL>"
        if fill_token not in self.tokenizer.get_vocab():
            self.tokenizer.add_special_tokens(
                {"additional_special_tokens": [fill_token]}
            )
            # 调整模型embedding层大小以适应新token
            self.qwen_model.resize_token_embeddings(len(self.tokenizer))

        # 获取<FILL> token的ID，方便后续使用
        self.fill_token_id = self.tokenizer.convert_tokens_to_ids(fill_token)

        # 获取Qwen的hidden size
        qwen_hidden_size = self.qwen_model.config.hidden_size

        # 初始化特征提取器
        self.feature_extractor = FeatureExtractor(
            vit_model_path=vit_model_path,
            wav2vec2_model_path=wav2vec2_model_path,
            vision_feature_dim=vision_feature_dim,
            audio_feature_dim=audio_feature_dim,
        )

        # 多模态投影器：主模型为 Co-Attention；baseline 使用更简单的融合策略。
        if baseline_type == "co_attention":
            self.multimodal_projector = MultiModalCoAttentionProjector(
                vision_dim=vision_feature_dim,
                audio_dim=audio_feature_dim,
                output_dim=qwen_hidden_size,
                hidden_dim=co_attention_hidden_dim,
                num_heads=co_attention_heads,
                num_layers=co_attention_layers,
                num_tokens=multimodal_tokens,
                use_self_attention=use_self_attention,
                use_cross_attention=use_cross_attention,
            )
        elif baseline_type == "concat":
            self.multimodal_projector = SimpleConcatProjector(
                vision_dim=vision_feature_dim,
                audio_dim=audio_feature_dim,
                output_dim=qwen_hidden_size,
                hidden_dim=co_attention_hidden_dim,
                num_tokens=multimodal_tokens,
            )
        elif baseline_type == "late_fusion":
            self.multimodal_projector = LateFusionProjector(
                vision_dim=vision_feature_dim,
                audio_dim=audio_feature_dim,
                output_dim=qwen_hidden_size,
                hidden_dim=co_attention_hidden_dim,
                num_tokens=multimodal_tokens,
            )
        else:
            self.multimodal_projector = TextOnlyPromptProjector(
                output_dim=qwen_hidden_size,
                num_tokens=multimodal_tokens,
            )

        # 确保投影器使用与主模型相同的数据类型
        model_dtype = next(self.qwen_model.parameters()).dtype
        self.multimodal_projector = self.multimodal_projector.to(dtype=model_dtype)

        # 配置LoRA
        if use_lora:
            target_modules = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
            )
            self.qwen_model = get_peft_model(self.qwen_model, lora_config)

        self.multimodal_tokens = multimodal_tokens

        # 序列长度管理
        self.max_sequence_length = max_sequence_length
        self.enable_length_warning = enable_length_warning

    def prepare_multimodal_inputs(
        self,
        images: torch.Tensor,
        audio_inputs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        准备多模态输入，使用External Modality-as-Prompt方式
        直接将视觉和音频特征通过Co-Attention融合后作为模型的全部输入embedding

        Args:
            images: [batch_size, 3, H, W] 图像
            audio_inputs: [batch_size, audio_len] 音频

        Returns:
            inputs_embeds: [batch_size, multimodal_tokens, hidden_size]
            attention_mask: [batch_size, multimodal_tokens]
        """
        batch_size = images.size(0)
        device = images.device

        # 获取Qwen模型的数据类型
        qwen_dtype = next(self.qwen_model.parameters()).dtype

        if self.baseline_type == "text_only":
            visual_feats = torch.zeros(
                batch_size, 1, self.vision_feature_dim, device=device, dtype=qwen_dtype
            )
            audio_feats = torch.zeros(
                batch_size, 1, self.audio_feature_dim, device=device, dtype=qwen_dtype
            )
        else:
            # 提取多模态特征
            multimodal_features = self.feature_extractor(
                images=images, audio_inputs=audio_inputs
            )

            # 通过融合模块处理
            visual_feats = multimodal_features["visual_feats"].to(
                dtype=qwen_dtype
            )  # [batch_size, N_v, D_v]
            audio_feats = multimodal_features["audio_feats"].to(
                dtype=qwen_dtype
            )  # [batch_size, T_a, D_a]

        # ── 消融：模态屏蔽 ────────────────────────────────────────────────
        # vision_only: 将音频特征清零，使 Co-Attention 仅能利用视觉信息
        # audio_only:  将视觉特征清零，使 Co-Attention 仅能利用音频信息
        if self.ablation_modality == "vision_only":
            audio_feats = torch.zeros_like(audio_feats)
        elif self.ablation_modality == "audio_only":
            visual_feats = torch.zeros_like(visual_feats)

        # Co-Attention融合，输出External Modality Embeddings
        fused_embeddings = self.multimodal_projector(
            visual_feats, audio_feats
        )  # [batch_size, N_tokens, D_q]

        # 创建注意力掩码
        attention_mask = torch.ones(
            batch_size, self.multimodal_tokens, device=device, dtype=torch.long
        )

        return fused_embeddings, attention_mask

    def forward(
        self,
        images: torch.Tensor,
        audio_inputs: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        json_data: Optional[Dict] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播 - 支持JSON模板训练模式和传统模式

        Args:
            images: [batch_size, 3, H, W] 图像
            audio_inputs: [batch_size, audio_len] 音频
            target_ids: [batch_size, seq_len] 目标文本token ids（传统模式）
            json_data: Dict 完整的JSON数据（JSON模板模式）
        """
        # ✅ 步骤1: 准备多模态前缀（只包含fused_embeddings）
        multimodal_embeds, multimodal_mask = self.prepare_multimodal_inputs(
            images=images, audio_inputs=audio_inputs
        )
        batch_size = multimodal_embeds.size(0)

        labels = None

        # 判断训练模式：JSON模板模式 vs 传统模式
        if json_data is not None:
            # JSON模板训练模式
            device = multimodal_embeds.device
            qwen_dtype = multimodal_embeds.dtype

            # 步骤2: 准备JSON模板数据
            prefix_str, completion_str = self.prepare_template_data(json_data)
            prefix_ids, completion_ids = self.tokenize_template_data(
                prefix_str, completion_str
            )

            # 移动到正确的设备
            prefix_ids = prefix_ids.to(device)
            completion_ids = completion_ids.to(device)

            # 为了匹配batch维度，扩展到batch_size
            prefix_ids = prefix_ids.unsqueeze(0).expand(batch_size, -1)  # [B, P]
            completion_ids = completion_ids.unsqueeze(0).expand(
                batch_size, -1
            )  # [B, C]

            # 步骤3: 获取embeddings
            prefix_embeds = self.qwen_model.get_input_embeddings()(prefix_ids).to(
                dtype=qwen_dtype
            )  # [B, P, D]
            completion_embeds = self.qwen_model.get_input_embeddings()(
                completion_ids
            ).to(dtype=qwen_dtype)  # [B, C, D]

            # 步骤4: 构造三段式输入
            inputs_embeds = torch.cat(
                [multimodal_embeds, prefix_embeds, completion_embeds], dim=1
            )  # [B, M+P+C, D]

            # 步骤5: 构造attention mask
            prefix_mask = torch.ones(
                batch_size, prefix_ids.size(1), device=device, dtype=torch.long
            )
            completion_mask = torch.ones(
                batch_size, completion_ids.size(1), device=device, dtype=torch.long
            )
            attention_mask = torch.cat(
                [multimodal_mask, prefix_mask, completion_mask], dim=1
            )  # [B, M+P+C]

            # 步骤6: 构造labels - 只在completion部分计算损失
            multimodal_len = multimodal_embeds.size(1)
            prefix_len = prefix_embeds.size(1)
            completion_len = completion_embeds.size(1)
            total_len = multimodal_len + prefix_len + completion_len

            labels = torch.full(
                (batch_size, total_len), -100, device=device, dtype=torch.long
            )
            # 只有completion部分参与损失计算
            labels[:, multimodal_len + prefix_len :] = completion_ids

        elif target_ids is not None:
            # 传统训练模式（保持原有逻辑）
            device = multimodal_embeds.device
            target_padding_mask = target_ids.eq(self.tokenizer.pad_token_id)
            # ✅ 步骤2a: 在每个 target_ids 序列末尾添加  <im_end> 标记
            im_end_tensor = torch.full(
                (batch_size, 1),
                self.tokenizer.eos_token_id,
                device=device,
                dtype=target_ids.dtype,
            )
            target_ids_with_end = torch.cat(
                [target_ids, im_end_tensor], dim=1
            )  # [B, T+1]
            target_seq_len_with_end = target_ids_with_end.shape[1]

            # ✅ 步骤2b: 构建最终的 inputs_embeds 和 attention_mask
            # inputs_embeds 只包含 multimodal_embeds
            inputs_embeds = multimodal_embeds  # [B, M, D]
            # attention_mask 只包含 multimodal_mask
            attention_mask = multimodal_mask  # [B, M]

            # ✅ 步骤2c: 构建正确的 labels
            # labels 的总长度是 多模态tokens + 目标文本tokens(包含结束符)
            total_labels_length = self.multimodal_tokens + target_seq_len_with_end
            labels = torch.full(
                (batch_size, total_labels_length), -100, device=device, dtype=torch.long
            )
            # 将 target_ids_with_end 放在 labels 的多模态部分之后
            labels[:, self.multimodal_tokens :] = target_ids_with_end  # [B, M + T + 1]
            labels[
                :, self.multimodal_tokens : self.multimodal_tokens + target_ids.shape[1]
            ].masked_fill_(
                target_padding_mask,
                -100,
            )

            # ✅ 步骤2d: 关键：将 target_ids_with_end 的 embeddings 拼接到 inputs_embeds 上，但不参与梯度计算
            # 这是为了让模型在训练时能够"看到"后续的文本，从而正确计算注意力和预测下一个token。
            # 注意：这里只在训练时进行，且拼接的embedding来自原始模型的词嵌入层。
            with torch.no_grad():  # 确保不会更新词嵌入层
                target_embeds = self.qwen_model.get_input_embeddings()(
                    target_ids_with_end
                ).to(dtype=multimodal_embeds.dtype)
            # 现在，完整的 inputs_embeds 是 [Multimodal_Prefix, Target_Text]
            inputs_embeds = torch.cat(
                [inputs_embeds, target_embeds], dim=1
            )  # [B, M + T + 1, D]
            # 相应地扩展 attention_mask
            target_mask = torch.cat(
                [
                    (~target_padding_mask).to(dtype=torch.long),
                    torch.ones(batch_size, 1, device=device, dtype=torch.long),
                ],
                dim=1,
            )
            attention_mask = torch.cat(
                [attention_mask, target_mask], dim=1
            )  # [B, M + T + 1]
        else:
            # 推理模式，只准备多模态部分
            inputs_embeds = multimodal_embeds
            attention_mask = multimodal_mask

        outputs = self.qwen_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )

        # 添加损失检查和处理
        if outputs.loss is not None:
            # 检查损失是否为nan或inf
            if torch.isnan(outputs.loss) or torch.isinf(outputs.loss):
                print(f"Warning: Invalid loss detected: {outputs.loss}")
                # 返回零损失避免训练中断
                outputs.loss = torch.tensor(
                    0.0, device=outputs.loss.device, dtype=outputs.loss.dtype
                )

        return outputs

    def generate(
        self,
        images: torch.Tensor,
        audio_inputs: torch.Tensor,
        json_template: Optional[Dict] = None,
        max_new_tokens: int = 256,
        **generation_kwargs,
    ) -> torch.Tensor:
        """
        生成文本 - 支持JSON模板和传统模式

        Args:
            images: [batch_size, 3, H, W] 图像
            audio_inputs: [batch_size, audio_len] 音频
            json_template: 可选的JSON模板，用于结构化生成
            max_new_tokens: 最大生成token数
        """

        # 准备多模态输入（External Modality-as-Prompt）
        multimodal_embeds, multimodal_mask = self.prepare_multimodal_inputs(
            images=images, audio_inputs=audio_inputs
        )

        if json_template is not None:
            # JSON模板推理模式：只使用 [multimodal_embeds, prefix_embeds]
            device = multimodal_embeds.device
            qwen_dtype = multimodal_embeds.dtype
            batch_size = multimodal_embeds.size(0)

            # 创建JSON模板字符串
            prefix_str = self.create_json_template(json_template)
            prefix_ids = self.tokenizer.encode(
                prefix_str, add_special_tokens=False, return_tensors="pt"
            )

            # 移动到正确的设备并扩展batch维度
            prefix_ids = prefix_ids.to(device).expand(batch_size, -1)

            # 获取prefix embeddings
            prefix_embeds = self.qwen_model.get_input_embeddings()(prefix_ids).to(
                dtype=qwen_dtype
            )

            # 构造输入：只包含 [multimodal_embeds, prefix_embeds]
            inputs_embeds = torch.cat([multimodal_embeds, prefix_embeds], dim=1)

            # 构造attention mask
            prefix_mask = torch.ones(
                batch_size, prefix_ids.size(1), device=device, dtype=torch.long
            )
            attention_mask = torch.cat([multimodal_mask, prefix_mask], dim=1)

        else:
            # 传统推理模式：只使用多模态输入
            inputs_embeds = multimodal_embeds
            attention_mask = multimodal_mask

        # 生成
        with torch.inference_mode():
            outputs = self.qwen_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **generation_kwargs,
            )

        return outputs

    def generate_multimodal_responses(
        self,
        images: torch.Tensor,
        audio_inputs: torch.Tensor,
        json_template: Optional[Dict] = None,
        max_new_tokens: int = 256,
        **generation_kwargs,
    ) -> list:
        """批量生成多模态回复。"""
        device = next(self.parameters()).device
        images = images.to(device)
        audio_inputs = audio_inputs.to(device)

        generated = self.generate(
            images=images,
            audio_inputs=audio_inputs,
            json_template=json_template,
            max_new_tokens=max_new_tokens,
            **generation_kwargs,
        )

        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)

    def generate_multimodal_response(
        self,
        images: torch.Tensor,
        audio_inputs: torch.Tensor,
        json_template: Optional[Dict] = None,
        max_new_tokens: int = 256,
        **generation_kwargs,
    ) -> str:
        """
        生成多模态回复 - 支持JSON模板和传统模式

        Args:
            images: 图像输入 [batch_size, 3, H, W]
            audio_inputs: 音频输入 [batch_size, audio_len]
            json_template: 可选的JSON模板，用于结构化生成
            max_new_tokens: 最大生成token数

        Returns:
            response: 生成的回复文本
        """
        responses = self.generate_multimodal_responses(
            images=images,
            audio_inputs=audio_inputs,
            json_template=json_template,
            max_new_tokens=max_new_tokens,
            **generation_kwargs,
        )

        return responses[0]

    def generate_with_template_batch(
        self,
        images: torch.Tensor,
        audio_inputs: torch.Tensor,
        template_keys: list,
        max_new_tokens: int = 2000,
        **generation_kwargs,
    ) -> list:
        """批量使用同一JSON模板进行结构化生成。"""
        json_template = {key: "<FILL>" for key in template_keys}
        generated_texts = self.generate_multimodal_responses(
            images=images,
            audio_inputs=audio_inputs,
            json_template=json_template,
            max_new_tokens=max_new_tokens,
            **generation_kwargs,
        )

        results = []
        for generated_text in generated_texts:
            try:
                results.append(json.loads(generated_text))
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse generated JSON: {generated_text}")
                results.append({"raw_output": generated_text})
        return results

    def generate_with_template(
        self,
        images: torch.Tensor,
        audio_inputs: torch.Tensor,
        template_keys: list,
        max_new_tokens: int = 2000,
        **generation_kwargs,
    ) -> Dict:
        """
        使用JSON模板进行结构化生成

        Args:
            images: 图像输入 [batch_size, 3, H, W]
            audio_inputs: 音频输入 [batch_size, audio_len]
            template_keys: JSON模板的键列表，例如 ["tip", "driver_emotion", "emotion_reflected"]
            max_new_tokens: 最大生成token数

        Returns:
            result: 包含生成内容的字典，如果解析失败则返回原始文本
        """
        # 构造JSON模板
        json_template = {key: "<FILL>" for key in template_keys}

        # 移动到正确的设备
        device = next(self.parameters()).device
        images = images.to(device)
        audio_inputs = audio_inputs.to(device)

        # 生成回复
        generated_text = self.generate_multimodal_response(
            images=images,
            audio_inputs=audio_inputs,
            json_template=json_template,
            max_new_tokens=max_new_tokens,
            **generation_kwargs,
        )

        # 尝试解析生成的JSON
        try:
            # 生成的文本应该是完整的JSON格式
            result = json.loads(generated_text)
            return result
        except json.JSONDecodeError:
            # 如果解析失败，返回原始文本
            print(f"Warning: Failed to parse generated JSON: {generated_text}")
            return {"raw_output": generated_text}

    def create_json_template(self, json_data: Dict) -> str:
        """
        创建JSON模板，将所有值替换为<FILL>

        Args:
            json_data: 完整的JSON数据字典

        Returns:
            template_str: 带<FILL>占位符的JSON模板字符串
        """
        template = {}
        for key in json_data.keys():
            template[key] = "<FILL>"
        return json.dumps(template, ensure_ascii=False)

    def prepare_template_data(self, json_data: Dict) -> Tuple[str, str]:
        """
        准备JSON模板训练数据

        Args:
            json_data: 完整的JSON数据字典

        Returns:
            prefix_str: 带<FILL>占位符的JSON模板
            completion_str: 完整的JSON字符串
        """
        prefix_str = self.create_json_template(json_data)
        completion_str = json.dumps(json_data, ensure_ascii=False)
        return prefix_str, completion_str

    def tokenize_template_data(
        self, prefix_str: str, completion_str: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对模板数据进行分词

        Args:
            prefix_str: JSON模板字符串
            completion_str: 完整JSON字符串

        Returns:
            prefix_ids: 模板部分的token ids
            completion_ids: 补全部分的token ids
        """
        # 分别对prefix和completion进行tokenization（不添加特殊tokens）
        prefix_ids = self.tokenizer.encode(
            prefix_str, add_special_tokens=False, return_tensors="pt"
        )
        completion_ids = self.tokenizer.encode(
            completion_str, add_special_tokens=False, return_tensors="pt"
        )

        # 为completion_ids添加eos_token，保持与传统模式的一致性
        eos_tensor = torch.tensor(
            [self.tokenizer.eos_token_id], dtype=completion_ids.dtype
        )
        completion_ids = torch.cat([completion_ids.squeeze(0), eos_tensor], dim=0)

        return prefix_ids.squeeze(0), completion_ids.squeeze(0)
