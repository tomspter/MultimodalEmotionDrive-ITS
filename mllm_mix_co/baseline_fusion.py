"""
Baseline fusion projectors for multimodal comparison experiments.

These modules share the same input/output contract as
MultiModalCoAttentionProjector:
    visual_feats: [B, V_len, D_v]
    audio_feats:  [B, A_len, D_a]
    output:       [B, num_tokens, D_qwen]
"""

from typing import Optional

import torch
import torch.nn as nn


class TextOnlyPromptProjector(nn.Module):
    """No-modality baseline: learned prompt tokens only."""

    def __init__(
        self,
        output_dim: int,
        num_tokens: int = 32,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.num_tokens = num_tokens
        self.prompt_embedding = nn.Parameter(torch.empty(num_tokens, output_dim))
        nn.init.normal_(self.prompt_embedding, std=init_std)

    def forward(
        self,
        vision_features: torch.Tensor,
        audio_features: torch.Tensor,
        vision_mask: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = vision_features.size(0)
        return self.prompt_embedding.unsqueeze(0).expand(batch_size, -1, -1)


class SimpleConcatProjector(nn.Module):
    """
    Simple feature-concatenation baseline.

    It mean-pools visual and audio sequences independently, concatenates the two
    global vectors, then generates the same number of Qwen-prefix tokens as the
    proposed Co-Attention model.
    """

    def __init__(
        self,
        vision_dim: int,
        audio_dim: int,
        output_dim: int,
        hidden_dim: int = 512,
        num_tokens: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.num_tokens = num_tokens

        self.fusion = nn.Sequential(
            nn.Linear(vision_dim + audio_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.sequence_generator = nn.Linear(hidden_dim, num_tokens * output_dim)
        self.position_embedding = nn.Parameter(torch.empty(num_tokens, output_dim))
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.position_embedding, std=0.02)

    @staticmethod
    def _masked_mean(
        features: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if mask is None:
            return features.mean(dim=1)
        mask = mask.unsqueeze(-1).to(dtype=features.dtype)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (features * mask).sum(dim=1) / denom

    def forward(
        self,
        vision_features: torch.Tensor,
        audio_features: torch.Tensor,
        vision_mask: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        vision_global = self._masked_mean(vision_features, vision_mask)
        audio_global = self._masked_mean(audio_features, audio_mask)
        fused = self.fusion(torch.cat([vision_global, audio_global], dim=-1))
        sequence = self.sequence_generator(fused)
        sequence = sequence.view(
            vision_features.size(0), self.num_tokens, self.output_dim
        )
        return sequence + self.position_embedding.unsqueeze(0)


class LateFusionProjector(nn.Module):
    """
    Late-fusion baseline.

    Visual and audio features are pooled and converted to prompt tokens by two
    independent branches. The branches are concatenated only after each modality
    has produced its own token representation. There is no explicit cross-modal
    attention or joint feature interaction inside this projector.
    """

    def __init__(
        self,
        vision_dim: int,
        audio_dim: int,
        output_dim: int,
        hidden_dim: int = 512,
        num_tokens: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.num_tokens = num_tokens
        self.vision_tokens = num_tokens // 2
        self.audio_tokens = num_tokens - self.vision_tokens

        self.vision_branch = self._build_branch(
            vision_dim, hidden_dim, self.vision_tokens, output_dim, dropout
        )
        self.audio_branch = self._build_branch(
            audio_dim, hidden_dim, self.audio_tokens, output_dim, dropout
        )
        self.position_embedding = nn.Parameter(torch.empty(num_tokens, output_dim))
        self._init_weights()

    @staticmethod
    def _build_branch(
        input_dim: int,
        hidden_dim: int,
        num_tokens: int,
        output_dim: int,
        dropout: float,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_tokens * output_dim),
        )

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.position_embedding, std=0.02)

    @staticmethod
    def _masked_mean(
        features: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if mask is None:
            return features.mean(dim=1)
        mask = mask.unsqueeze(-1).to(dtype=features.dtype)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (features * mask).sum(dim=1) / denom

    def forward(
        self,
        vision_features: torch.Tensor,
        audio_features: torch.Tensor,
        vision_mask: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = vision_features.size(0)
        vision_global = self._masked_mean(vision_features, vision_mask)
        audio_global = self._masked_mean(audio_features, audio_mask)

        vision_sequence = self.vision_branch(vision_global)
        vision_sequence = vision_sequence.view(
            batch_size, self.vision_tokens, self.output_dim
        )

        audio_sequence = self.audio_branch(audio_global)
        audio_sequence = audio_sequence.view(
            batch_size, self.audio_tokens, self.output_dim
        )

        sequence = torch.cat([vision_sequence, audio_sequence], dim=1)
        return sequence + self.position_embedding.unsqueeze(0)
