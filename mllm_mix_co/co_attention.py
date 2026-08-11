"""
Co-Attention 融合层实现
用于融合视觉和音频特征，实现跨模态注意力机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class CoAttentionLayer(nn.Module):
    """
    Co-Attention 层实现
    允许视觉和音频特征相互关注，实现更好的多模态融合
    """

    def __init__(
        self,
        vision_dim: int,
        audio_dim: int,
        hidden_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        use_self_attention: bool = True,
        use_cross_attention: bool = True,
    ):
        super().__init__()

        self.vision_dim = vision_dim
        self.audio_dim = audio_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.use_self_attention = use_self_attention
        self.use_cross_attention = use_cross_attention

        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        # 投影层，将不同模态映射到统一的隐藏空间
        self.vision_proj = nn.Linear(vision_dim, hidden_dim)
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)

        # 自注意力层（消融：use_self_attention=False 时跳过）
        if use_self_attention:
            self.vision_self_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )

            self.audio_self_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )

        # 交叉注意力层（消融：use_cross_attention=False 时跳过）
        if use_cross_attention:
            self.vision_to_audio_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )

            self.audio_to_vision_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )

        # 前馈网络
        self.vision_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

        self.audio_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

        # 层归一化
        # norm1: 自注意力后；norm2: 交叉注意力后；norm3: FFN后
        if use_layernorm:
            self.vision_norm1 = nn.LayerNorm(hidden_dim)
            self.vision_norm2 = nn.LayerNorm(hidden_dim)
            self.vision_norm3 = nn.LayerNorm(hidden_dim)

            self.audio_norm1 = nn.LayerNorm(hidden_dim)
            self.audio_norm2 = nn.LayerNorm(hidden_dim)
            self.audio_norm3 = nn.LayerNorm(hidden_dim)
        else:
            self.vision_norm1 = nn.Identity()
            self.vision_norm2 = nn.Identity()
            self.vision_norm3 = nn.Identity()

            self.audio_norm1 = nn.Identity()
            self.audio_norm2 = nn.Identity()
            self.audio_norm3 = nn.Identity()

        # 融合层
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.ones_(module.weight)
                torch.nn.init.zeros_(module.bias)

    def forward(
        self,
        vision_features: torch.Tensor,
        audio_features: torch.Tensor,
        vision_mask: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            vision_features: [batch_size, vision_seq_len, vision_dim] 视觉特征
            audio_features: [batch_size, audio_seq_len, audio_dim] 音频特征
            vision_mask: [batch_size, vision_seq_len] 视觉特征掩码
            audio_mask: [batch_size, audio_seq_len] 音频特征掩码

        Returns:
            vision_enhanced: [batch_size, vision_seq_len, hidden_dim] 增强的视觉特征
            audio_enhanced: [batch_size, audio_seq_len, hidden_dim] 增强的音频特征
            fused_features: [batch_size, hidden_dim] 融合特征
        """
        batch_size = vision_features.size(0)

        # 投影到统一空间
        vision_proj = self.vision_proj(vision_features)  # [B, V_len, hidden_dim]
        audio_proj = self.audio_proj(audio_features)  # [B, A_len, hidden_dim]

        # ── 消融：模态内自注意力 ──────────────────────────────────────────
        if self.use_self_attention:
            vision_self_out, _ = self.vision_self_attn(
                vision_proj,
                vision_proj,
                vision_proj,
                key_padding_mask=~vision_mask if vision_mask is not None else None,
            )
            vision_proj = self.vision_norm1(vision_proj + vision_self_out)

            audio_self_out, _ = self.audio_self_attn(
                audio_proj,
                audio_proj,
                audio_proj,
                key_padding_mask=~audio_mask if audio_mask is not None else None,
            )
            audio_proj = self.audio_norm1(audio_proj + audio_self_out)

        # ── 消融：跨模态交叉注意力 ───────────────────────────────────────
        if self.use_cross_attention:
            vision_cross_out, _ = self.vision_to_audio_attn(
                vision_proj,
                audio_proj,
                audio_proj,
                key_padding_mask=~audio_mask if audio_mask is not None else None,
            )
            vision_enhanced = self.vision_norm2(vision_proj + vision_cross_out)

            audio_cross_out, _ = self.audio_to_vision_attn(
                audio_proj,
                vision_proj,
                vision_proj,
                key_padding_mask=~vision_mask if vision_mask is not None else None,
            )
            audio_enhanced = self.audio_norm2(audio_proj + audio_cross_out)
        else:
            # 无交叉注意力时直接透传（norm2 仍做归一化保持维度一致）
            vision_enhanced = self.vision_norm2(vision_proj)
            audio_enhanced = self.audio_norm2(audio_proj)

        # 前馈网络
        vision_ffn_out = self.vision_ffn(vision_enhanced)
        vision_enhanced = self.vision_norm3(vision_enhanced + vision_ffn_out)

        audio_ffn_out = self.audio_ffn(audio_enhanced)
        audio_enhanced = self.audio_norm3(audio_enhanced + audio_ffn_out)

        # 全局融合：使用注意力权重加权平均
        if vision_mask is not None:
            vision_mask_expanded = vision_mask.unsqueeze(-1).float()
            vision_global = (vision_enhanced * vision_mask_expanded).sum(
                dim=1
            ) / vision_mask_expanded.sum(dim=1)
        else:
            vision_global = vision_enhanced.mean(dim=1)

        if audio_mask is not None:
            audio_mask_expanded = audio_mask.unsqueeze(-1).float()
            audio_global = (audio_enhanced * audio_mask_expanded).sum(
                dim=1
            ) / audio_mask_expanded.sum(dim=1)
        else:
            audio_global = audio_enhanced.mean(dim=1)

        # 融合全局特征
        combined_global = torch.cat(
            [vision_global, audio_global], dim=-1
        )  # [B, hidden_dim * 2]
        fused_features = self.fusion_layer(combined_global)  # [B, hidden_dim]

        return vision_enhanced, audio_enhanced, fused_features


class MultiModalCoAttentionProjector(nn.Module):
    """
    多模态Co-Attention投影器
    整合Co-Attention层和投影到目标维度的功能
    """

    def __init__(
        self,
        vision_dim: int,
        audio_dim: int,
        output_dim: int,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        num_tokens: int = 32,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        use_self_attention: bool = True,
        use_cross_attention: bool = True,
    ):
        super().__init__()

        self.vision_dim = vision_dim
        self.audio_dim = audio_dim
        self.output_dim = output_dim
        self.num_tokens = num_tokens
        self.hidden_dim = hidden_dim

        # 多层Co-Attention
        self.co_attention_layers = nn.ModuleList(
            [
                CoAttentionLayer(
                    vision_dim=vision_dim if i == 0 else hidden_dim,
                    audio_dim=audio_dim if i == 0 else hidden_dim,
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    use_layernorm=use_layernorm,
                    use_self_attention=use_self_attention,
                    use_cross_attention=use_cross_attention,
                )
                for i in range(num_layers)
            ]
        )

        # 0806 用于生成序列的 nn.Linear 层 ---
        # 将融合后的特征 [B, hidden_dim] 映射成一个扁平的序列 [B, num_tokens * output_dim]
        self.sequence_generator = nn.Linear(hidden_dim, num_tokens * output_dim)

        # 输出投影层
        self.output_projector = nn.Sequential(
            nn.Linear(hidden_dim, output_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim * 2, output_dim),
        )

        if use_layernorm:
            self.output_projector.add_module("layernorm", nn.LayerNorm(output_dim))

        # 可学习的位置编码
        self.position_embedding = nn.Parameter(torch.randn(num_tokens, output_dim))

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for module in self.output_projector:
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

        # 位置编码初始化
        torch.nn.init.normal_(self.position_embedding, std=0.02)

    def forward(
        self,
        vision_features: torch.Tensor,
        audio_features: torch.Tensor,
        vision_mask: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播
        Args:
            vision_features: [batch_size, vision_seq_len, vision_dim] 视觉特征
            audio_features: [batch_size, audio_seq_len, audio_dim] 音频特征
            vision_mask: [batch_size, vision_seq_len] 视觉特征掩码
            audio_mask: [batch_size, audio_seq_len] 音频特征掩码

        Returns:
            projected_features: [batch_size, num_tokens, output_dim] 投影后的融合特征
        """
        batch_size = vision_features.size(0)

        # 通过多层Co-Attention处理
        vision_feats = vision_features
        audio_feats = audio_features

        for co_attn_layer in self.co_attention_layers:
            vision_feats, audio_feats, fused_feats = co_attn_layer(
                vision_feats, audio_feats, vision_mask, audio_mask
            )

        # # 最终获取融合特征
        # final_vision_feats, final_audio_feats, final_fused_feats = co_attn_layer(
        #     vision_feats, audio_feats, vision_mask, audio_mask
        # )

        # 投影到输出维度
        # projected = self.output_projector(fused_feats)  # [batch_size, output_dim]
        # 扩展到指定数量的tokens
        # projected = projected.unsqueeze(1).repeat(1, self.num_tokens, 1)  # [batch_size, num_tokens, output_dim]

        # 0806 移除复制操作，使用 sequence_generator
        # 1. 使用 sequence_generator 生成一个扁平的序列
        sequence_flat = self.sequence_generator(
            fused_feats
        )  # [B, num_tokens * output_dim]
        # 2. 重塑为 [B, num_tokens, output_dim] 的序列
        projected = sequence_flat.view(
            batch_size, self.num_tokens, self.output_dim
        )  # [B, N, D]

        # 添加位置编码
        projected = projected + self.position_embedding.unsqueeze(0)

        return projected
