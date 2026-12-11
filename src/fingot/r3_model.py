from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .r3_operators import (
    CompiledDiscreteContinuousOperator,
    DiscreteContinuousOperator,
    check_operator,
)


class OperatorAttention(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)
        self.op_bias = nn.Linear(hidden_dim, heads)
        self.op_value = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden: torch.Tensor,
        operator_token: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, nodes, _ = hidden.shape
        q = self.q(hidden).view(batch, nodes, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(hidden).view(batch, nodes, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(hidden).view(batch, nodes, self.heads, self.head_dim).transpose(1, 2)
        pair = (
            operator_token[:, :, None, :]
            + operator_token[:, None, :, :]
        )
        bias = self.op_bias(pair).permute(0, 3, 1, 2)
        operator_value = self.op_value(pair).reshape(
            batch,
            nodes,
            nodes,
            self.heads,
            self.head_dim,
        ).permute(0, 3, 1, 2, 4)
        values = v[:, :, :, None, :] + operator_value
        logits = torch.einsum("bhid,bhjd->bhij", q, k) / (self.head_dim ** 0.5)
        logits = logits + bias
        logits = logits.masked_fill(
            ~mask[:, None, None, :],
            torch.finfo(logits.dtype).min,
        )
        weights = self.dropout(torch.softmax(logits, dim=-1))
        context = torch.einsum("bhij,bhijd->bhid", weights, values)
        context = context.transpose(1, 2).reshape(batch, nodes, self.hidden_dim)
        return self.out(context)


class OperatorTransformerLayer(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.attention = OperatorAttention(hidden_dim, heads, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        operator_token: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.norm1(
            hidden + self.attention(hidden, operator_token, mask)
        )
        hidden = self.norm2(hidden + self.ffn(hidden))
        return hidden * mask[..., None].to(hidden.dtype)


class R3JointOperatorTransformer(nn.Module):
    def __init__(
        self,
        program: DiscreteContinuousOperator,
        state_mean: torch.Tensor,
        state_scale: torch.Tensor,
        codebook_1: int,
        codebook_2: int,
        code_1_dim: int = 5,
        code_2_dim: int = 3,
        local_dim: int = 6,
        hidden_dim: int = 64,
        heads: int = 4,
        temporal_layers: int = 1,
        global_layers: int = 2,
        dropout: float = 0.1,
        residual_gate_init: float = 0.05,
        residual_gate_min: float = 0.02,
        residual_gate_max: float = 0.25,
    ) -> None:
        super().__init__()
        self.program = program
        self.runtime = CompiledDiscreteContinuousOperator(program)
        self.contract = check_operator(program)
        self.register_buffer("state_mean", state_mean.float())
        self.register_buffer("state_scale", state_scale.float())
        self.code_1 = nn.Embedding(codebook_1, code_1_dim)
        self.code_2 = nn.Embedding(codebook_2, code_2_dim)
        nn.init.normal_(self.code_1.weight, std=0.10)
        nn.init.normal_(self.code_2.weight, std=0.10)
        if program.parameter_count:
            self.operator_params = nn.Parameter(
                torch.tensor(program.initial_params, dtype=torch.float32)
            )
        else:
            self.operator_params = None
        self.residual_projection = nn.Linear(state_mean.numel(), 4)
        token_input_dim = (
            state_mean.numel()
            + code_1_dim
            + code_2_dim
            + 4
            + 2
            + 8
        )
        self.operator_token_encoder = nn.Sequential(
            nn.Linear(token_input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.local_input = nn.Linear(local_dim + code_1_dim + code_2_dim, hidden_dim)
        local_layer = nn.TransformerEncoderLayer(
            hidden_dim,
            heads,
            hidden_dim * 4,
            dropout,
            batch_first=True,
            activation="gelu",
        )
        self.local_transformer = nn.TransformerEncoder(
            local_layer,
            temporal_layers,
            enable_nested_tensor=False,
        )
        self.global_transformer = nn.ModuleList(
            [
                OperatorTransformerLayer(hidden_dim, heads, dropout)
                for _ in range(global_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.residual_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        self.residual_log_scale = nn.Parameter(
            torch.tensor(
                torch.log(torch.tensor(residual_gate_init)).item(),
                dtype=torch.float32,
            )
        )
        self.residual_gate_min = float(residual_gate_min)
        self.residual_gate_max = float(residual_gate_max)

    def normalize_state(self, state_raw: torch.Tensor) -> torch.Tensor:
        state = (state_raw - self.state_mean) / self.state_scale
        return torch.nan_to_num(
            state,
            nan=0.0,
            posinf=8.0,
            neginf=-8.0,
        ).clamp(-8.0, 8.0)

    def existing_operator(self, state_norm: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        funding = state_norm[..., 14]
        centered = funding - (
            funding * mask.to(funding.dtype)
        ).sum(dim=1, keepdim=True) / mask.to(funding.dtype).sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        return centered * mask.to(centered.dtype)

    def forward(
        self,
        state_raw: torch.Tensor,
        local_seq: torch.Tensor,
        code1: torch.Tensor,
        code2: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        state_norm = self.normalize_state(state_raw)
        existing = self.existing_operator(state_norm, mask)
        code1_embedding = self.code_1(code1.clamp(0, self.code_1.num_embeddings - 1))
        code2_embedding = self.code_2(code2.clamp(0, self.code_2.num_embeddings - 1))
        score = self.runtime.forward(
            state_norm,
            code1_embedding,
            code2_embedding,
            existing,
            mask,
            self.operator_params,
        )
        score = score * mask.to(score.dtype)
        residual_state = self.residual_projection(state_norm)
        market_features = state_norm[
            :, :, [8, 9, 14, 15, 16, 21, 25, 26]
        ]
        token_input = torch.cat(
            [
                state_norm,
                code1_embedding,
                code2_embedding,
                residual_state,
                existing[..., None],
                score[..., None],
                market_features,
            ],
            dim=-1,
        )
        operator_token = self.operator_token_encoder(token_input)
        operator_token = operator_token * mask[..., None].to(operator_token.dtype)
        local = torch.cat(
            [
                local_seq,
                code1_embedding[:, :, None, :].expand(
                    -1,
                    -1,
                    local_seq.shape[2],
                    -1,
                ),
                code2_embedding[:, :, None, :].expand(
                    -1,
                    -1,
                    local_seq.shape[2],
                    -1,
                ),
            ],
            dim=-1,
        )
        local = self.local_input(local)
        local = self.local_transformer(
            local.reshape(
                local.shape[0] * local.shape[1],
                local.shape[2],
                local.shape[3],
            )
        )
        local_last = local[:, -1].reshape(
            state_raw.shape[0],
            state_raw.shape[1],
            -1,
        )
        hidden = operator_token + local_last
        for layer in self.global_transformer:
            hidden = layer(hidden, operator_token, mask)
        hidden = self.final_norm(hidden)
        residual = self.residual_head(hidden).squeeze(-1)
        residual = residual - (
            residual * mask.to(residual.dtype)
        ).sum(dim=1, keepdim=True) / mask.to(residual.dtype).sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1.0)
        residual = torch.tanh(residual) * mask.to(residual.dtype)
        residual_scale = torch.exp(self.residual_log_scale).clamp(
            self.residual_gate_min,
            self.residual_gate_max,
        )
        final_score = score + residual_scale * residual
        final_score = final_score * mask.to(final_score.dtype)
        return {
            "score": final_score,
            "operator_score": score,
            "transformer_residual": residual,
            "residual_scale": residual_scale,
            "existing": existing,
            "state_norm": state_norm,
            "code1_embedding": code1_embedding,
            "code2_embedding": code2_embedding,
            "operator_token": operator_token,
        }

    def architecture_summary(self) -> dict[str, Any]:
        return {
            "parameters": int(sum(parameter.numel() for parameter in self.parameters())),
            "operator_sha256": self.program.sha256,
            "operator_contract": self.contract,
            "code1_dim": self.code_1.embedding_dim,
            "code2_dim": self.code_2.embedding_dim,
            "hidden_dim": self.operator_token_encoder[0].out_features,
            "global_layers": len(self.global_transformer),
            "temporal_layers": len(self.local_transformer.layers),
        }

