from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .operators import CompiledOperatorProgram, OperatorProgram, compile_program


class FinancialGraphOperatorTransformer(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        residual_dim: int,
        codebook_1: int,
        codebook_2: int,
        program: OperatorProgram,
        hidden_dim: int = 64,
        temporal_layers: int = 1,
        global_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        operator_dim: int = 4,
        target_scale: float = 0.01,
    ) -> None:
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.hidden_dim = int(hidden_dim)
        self.operator_dim = int(operator_dim)
        self.target_scale = float(target_scale)
        self.program = program
        self.operator_runtime = CompiledOperatorProgram(program)
        self.contract = compile_program(program)

        self.code_1 = nn.Embedding(codebook_1, 3)
        self.code_2 = nn.Embedding(codebook_2, 2)
        self.residual_code = nn.Linear(residual_dim, 1)
        code_dim = 6
        self.input_projection = nn.Linear(node_dim + code_dim, hidden_dim)
        self.temporal = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=temporal_layers,
            batch_first=True,
            dropout=dropout if temporal_layers > 1 else 0.0,
        )
        self.relation_edge = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.relation_projection = nn.Sequential(
            nn.Linear(edge_dim + operator_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.relation_gate = nn.Sequential(
            nn.Linear(edge_dim + operator_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.node_operator_projection = nn.Linear(operator_dim, hidden_dim)
        self.node_gate = nn.Sequential(
            nn.Linear(hidden_dim + operator_dim + edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.layers = nn.ModuleList()
        for _ in range(global_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "q": nn.Linear(hidden_dim, hidden_dim),
                        "k": nn.Linear(hidden_dim, hidden_dim),
                        "v": nn.Linear(hidden_dim, hidden_dim),
                        "bias": nn.Sequential(
                            nn.Linear(edge_dim, hidden_dim),
                            nn.GELU(),
                            nn.Linear(hidden_dim, heads),
                        ),
                        "out": nn.Linear(hidden_dim, hidden_dim),
                        "norm1": nn.LayerNorm(hidden_dim),
                        "norm2": nn.LayerNorm(hidden_dim),
                        "ffn": nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim * 4),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(hidden_dim * 4, hidden_dim),
                        ),
                    }
                )
            )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, 1)
        self.logvar_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        self.last_diagnostics: dict[str, float] = {}

    def _code_embedding(
        self,
        code1: torch.Tensor,
        code2: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        embedded = torch.cat(
            [self.code_1(code1), self.code_2(code2), self.residual_code(residual)],
            dim=-1,
        )
        return torch.nan_to_num(embedded, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)

    def forward(
        self,
        x_seq: torch.Tensor,
        graph: torch.Tensor,
        graph_raw: torch.Tensor,
        state_raw: torch.Tensor,
        code1: torch.Tensor,
        code2: torch.Tensor,
        residual: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, nodes, steps, features = x_seq.shape
        code = self._code_embedding(code1, code2, residual)
        x = torch.cat(
            [x_seq, code[:, :, None, :].expand(batch, nodes, steps, code.shape[-1])],
            dim=-1,
        )
        local, _ = self.temporal(self.input_projection(x).reshape(batch * nodes, steps, -1))
        hidden = local[:, -1].reshape(batch, nodes, self.hidden_dim)

        edge = torch.nan_to_num(graph, nan=0.0, posinf=0.0, neginf=0.0)
        relation = self.operator_runtime.relation_forward(
            state_raw,
            state_raw,
            graph_raw,
            code,
            code,
            state_raw.mean(dim=1),
            self.operator_dim,
        )
        relation_cat = torch.cat([edge, relation], dim=-1)
        relation_token = self.relation_projection(relation_cat)
        relation_token = relation_token * torch.sigmoid(self.relation_gate(relation_cat))
        edge_token = self.relation_edge(edge)
        relation_token = relation_token + edge_token
        relation_rms = relation_token.detach().square().mean().sqrt()

        for layer in self.layers:
            q = layer["q"](hidden)
            k = layer["k"](hidden)
            v = layer["v"](hidden)
            logits = torch.einsum("bnd,bmd->bnm", q, k) / (self.hidden_dim ** 0.5)
            bias = layer["bias"](edge).permute(0, 3, 1, 2)
            logits = logits[:, None, :, :] + bias
            weights = torch.softmax(logits, dim=-1)
            values = v[:, None, :, :] + relation_token
            context = torch.einsum("bhnm,bnmd->bhnd", weights, values)
            context = context.mean(dim=1)
            hidden = layer["norm1"](hidden + layer["out"](context))
            hidden = layer["norm2"](hidden + layer["ffn"](hidden))

        edge_summary = edge.mean(dim=2)
        node_op = self.operator_runtime.node_forward(
            state_raw,
            code,
            state_raw.mean(dim=1),
            edge_summary,
            self.operator_dim,
        )
        gate = torch.sigmoid(
            self.node_gate(torch.cat([hidden, node_op, edge_summary], dim=-1))
        )
        hidden = self.final_norm(
            hidden + gate * self.node_operator_projection(node_op)
        )
        mu_scaled = self.mean_head(hidden).squeeze(-1)
        logvar_scaled = torch.clamp(self.logvar_head(hidden).squeeze(-1), -8.0, 4.0)
        mu = mu_scaled * self.target_scale
        sigma = torch.exp(0.5 * logvar_scaled) * self.target_scale
        relative = mu - mu.mean(dim=1, keepdim=True)
        self.last_diagnostics = {
            "relation_token_rms": float(relation_rms),
            "node_gate_mean": float(gate.detach().mean()),
            "edge_token_rms": float(edge_token.detach().square().mean().sqrt()),
        }
        return {
            "mu_scaled": mu_scaled,
            "logvar_scaled": logvar_scaled,
            "mu": mu,
            "sigma": sigma,
            "relative": relative,
        }

    def architecture_summary(self) -> dict[str, Any]:
        parameters = sum(parameter.numel() for parameter in self.parameters())
        return {
            "parameters": int(parameters),
            "node_features": self.node_dim,
            "edge_features": self.edge_dim,
            "hidden_dim": self.hidden_dim,
            "global_layers": len(self.layers),
            "operator_sha256": self.program.sha256,
            "operator_contract": self.contract,
        }

