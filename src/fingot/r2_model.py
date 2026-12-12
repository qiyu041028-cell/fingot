from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .operators import CompiledOperatorProgram, OperatorProgram, compile_program


class R2GraphOperatorTransformer(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        residual_dim: int,
        local_dim: int,
        codebook_1: int,
        codebook_2: int,
        program: OperatorProgram,
        local_mean: torch.Tensor,
        local_scale: torch.Tensor,
        state_mean: torch.Tensor,
        state_scale: torch.Tensor,
        edge_mean: torch.Tensor,
        edge_scale: torch.Tensor,
        hidden_dim: int = 96,
        temporal_layers: int = 1,
        global_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        operator_dim: int = 4,
        horizons: int = 4,
        residual_gate_init: float = 0.25,
        residual_scale_max: float = 0.08,
        state_width: int = 16,
        dynamic_iterations: int = 1,
        predict_funding: bool = False,
        conditional_fusion: bool = False,
    ) -> None:
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.local_dim = int(local_dim)
        self.hidden_dim = int(hidden_dim)
        self.operator_dim = int(operator_dim)
        self.horizons = int(horizons)
        self.residual_scale_max = float(residual_scale_max)
        self.conditional_fusion = conditional_fusion
        self.program = program
        self.operator_runtime = CompiledOperatorProgram(program)
        self.contract = compile_program(
            program,
            state_dim=self.node_dim,
            edge_dim=self.edge_dim,
            horizons=self.horizons,
            operator_dim=self.operator_dim,
        )
        self.register_buffer("local_mean", local_mean.float())
        self.register_buffer("local_scale", local_scale.float())
        self.register_buffer("state_mean", state_mean.float())
        self.register_buffer("state_scale", state_scale.float())
        self.register_buffer("edge_mean", edge_mean.float())
        self.register_buffer("edge_scale", edge_scale.float())

        self.code_1 = nn.Embedding(codebook_1, 3)
        self.code_2 = nn.Embedding(codebook_2, 2)
        self.residual_code = nn.Linear(residual_dim, 1)
        code_dim = 6
        self.input_projection = nn.Linear(local_dim + code_dim, hidden_dim)
        self.temporal = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=temporal_layers,
            batch_first=True,
            dropout=dropout if temporal_layers > 1 else 0.0,
        )
        self.state_projection = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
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
        self.layers = nn.ModuleList(
            [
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
                for _ in range(global_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.mean_head = nn.Linear(hidden_dim, self.horizons)
        self.logvar_head = nn.Linear(hidden_dim, self.horizons)
        # Start close to the prior without blocking the first backward pass.
        nn.init.normal_(self.mean_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.mean_head.bias)
        self.prior_gate = nn.Parameter(torch.ones(self.horizons))
        self.residual_log_scale = nn.Parameter(
            torch.full((self.horizons,), torch.log(torch.tensor(float(residual_gate_init))).item())
        )
        if program.parameter_count:
            self.operator_params = nn.Parameter(torch.tensor(program.initial_params, dtype=torch.float32))
        else:
            self.operator_params = None
        if program.prior_params:
            self.register_buffer("prior_params", torch.tensor(program.prior_params, dtype=torch.float32))
        else:
            self.prior_params = None
        self.dynamic_iterations = int(dynamic_iterations)
        if self.dynamic_iterations > 1:
            self.state_width = int(state_width)
            self.state_to_operator = nn.Linear(self.state_width, self.node_dim)
            self.state_update = nn.Sequential(
                nn.Linear(self.state_width + self.hidden_dim + self.operator_dim + self.edge_dim, 128),
                nn.GELU(),
                nn.Linear(128, self.state_width),
            )
        if predict_funding:
            self.funding_head = nn.Linear(self.hidden_dim, 1)
            nn.init.normal_(self.funding_head.weight, mean=0.0, std=1e-5)
            nn.init.zeros_(self.funding_head.bias)
        self.last_diagnostics: dict[str, Any] = {}
        self.iteration_diagnostics: list[dict[str, Any]] = []
        self.iteration_gradient_norms: list[dict[str, Any]] = []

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
        local_seq: torch.Tensor,
        state_raw: torch.Tensor,
        graph_raw: torch.Tensor,
        code1: torch.Tensor,
        code2: torch.Tensor,
        residual: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, nodes, steps, _ = local_seq.shape
        mask_float = mask.to(local_seq.dtype).unsqueeze(-1)
        state_norm = torch.nan_to_num(
            (state_raw - self.state_mean) / self.state_scale,
            nan=0.0,
            posinf=8.0,
            neginf=-8.0,
        ).clamp(-8.0, 8.0)
        local_norm = torch.nan_to_num(
            (local_seq - self.local_mean) / self.local_scale,
            nan=0.0,
            posinf=8.0,
            neginf=-8.0,
        ).clamp(-8.0, 8.0)
        edge_norm = torch.nan_to_num(
            (graph_raw - self.edge_mean) / self.edge_scale,
            nan=0.0,
            posinf=8.0,
            neginf=-8.0,
        ).clamp(-8.0, 8.0)
        graph_operator = torch.nan_to_num(
            graph_raw,
            nan=0.0,
            posinf=100.0,
            neginf=-100.0,
        ).clamp(-100.0, 100.0)
        code = self._code_embedding(code1, code2, residual)
        local_input = torch.cat(
            [local_norm, code[:, :, None, :].expand(batch, nodes, steps, code.shape[-1])],
            dim=-1,
        )
        local, _ = self.temporal(
            self.input_projection(local_input).reshape(batch * nodes, steps, -1)
        )
        hidden = local[:, -1].reshape(batch, nodes, self.hidden_dim)
        hidden = (hidden + self.state_projection(state_norm)) * mask_float

        edge_summary = (
            (edge_norm * mask[:, None, :, None].to(edge_norm.dtype)).sum(dim=2)
            / mask.sum(dim=1, keepdim=True).clamp_min(1).unsqueeze(-1).to(edge_norm.dtype)
        )
        internal_state = (
            torch.zeros(batch, nodes, self.state_width, device=hidden.device, dtype=hidden.dtype)
            if self.dynamic_iterations > 1
            else None
        )
        relation = None
        node_op = None
        gate = None
        self.iteration_diagnostics = []
        self.iteration_gradient_norms = []
        for iteration in range(self.dynamic_iterations):
            if internal_state is None:
                operator_state = state_norm
            else:
                operator_state = (state_norm + self.state_to_operator(internal_state)).clamp(-8.0, 8.0)
            market_state = (
                (operator_state * mask_float).sum(dim=1)
                / mask_float.sum(dim=1).clamp_min(1.0)
            )
            relation = self.operator_runtime.relation_forward(
                operator_state,
                operator_state,
                graph_operator,
                code,
                code,
                market_state,
                self.operator_dim,
                self.operator_params,
            )
            relation_cat = torch.cat([edge_norm, relation], dim=-1)
            relation_token = self.relation_projection(relation_cat)
            relation_token = relation_token * torch.sigmoid(self.relation_gate(relation_cat))
            relation_token = relation_token + self.relation_edge(edge_norm)
            relation_token = relation_token * mask[:, None, :, None].to(relation_token.dtype)
            for layer in self.layers:
                q = layer["q"](hidden)
                k = layer["k"](hidden)
                v = layer["v"](hidden)
                logits = torch.einsum("bnd,bmd->bnm", q, k) / (self.hidden_dim ** 0.5)
                bias = layer["bias"](edge_norm).permute(0, 3, 1, 2)
                logits = logits[:, None, :, :] + bias
                logits = logits.masked_fill(
                    ~mask[:, None, None, :],
                    torch.finfo(logits.dtype).min,
                )
                weights = torch.softmax(logits, dim=-1)
                values = v[:, None, :, :] + relation_token
                context = torch.einsum("bhnm,bnmd->bhnd", weights, values).mean(dim=1)
                hidden = layer["norm1"](hidden + layer["out"](context))
                hidden = layer["norm2"](hidden + layer["ffn"](hidden))
                hidden = hidden * mask_float
            node_op = self.operator_runtime.node_forward(
                operator_state,
                code,
                market_state,
                edge_summary,
                self.operator_dim,
                self.operator_params,
            )
            gate = torch.sigmoid(
                self.node_gate(torch.cat([hidden, node_op, edge_summary], dim=-1))
            )
            hidden = self.final_norm(hidden + gate * self.node_operator_projection(node_op))
            relation_token_rms = float(
                relation_token.detach().square().mean().sqrt()
            )
            self.iteration_diagnostics.append(
                {
                    "iteration": iteration,
                    "operator_state_rms": float(
                        operator_state.detach().square().mean().sqrt()
                    ),
                    "relation_rms": float(relation.detach().square().mean().sqrt()),
                    "relation_token_rms": relation_token_rms,
                    "node_operator_rms": float(
                        node_op.detach().square().mean().sqrt()
                    ),
                    "hidden_rms": float(hidden.detach().square().mean().sqrt()),
                    "state_saturation": float(
                        (internal_state.detach().abs() > 0.9).float().mean()
                    )
                    if internal_state is not None
                    else 0.0,
                }
            )
            if torch.is_grad_enabled() and relation.requires_grad:
                relation.register_hook(
                    lambda grad, idx=iteration: self.iteration_gradient_norms.append(
                        {
                            "iteration": idx,
                            "tensor": "relation",
                            "grad_l2": float(grad.square().sum().sqrt()),
                        }
                    )
                )
            if torch.is_grad_enabled() and node_op.requires_grad:
                node_op.register_hook(
                    lambda grad, idx=iteration: self.iteration_gradient_norms.append(
                        {
                            "iteration": idx,
                            "tensor": "node_operator",
                            "grad_l2": float(grad.square().sum().sqrt()),
                        }
                    )
                )
            if internal_state is not None and iteration + 1 < self.dynamic_iterations:
                update = self.state_update(
                    torch.cat([internal_state, hidden, node_op, edge_summary], dim=-1)
                )
                internal_state = torch.tanh(internal_state + update) * mask_float
                if torch.is_grad_enabled() and internal_state.requires_grad:
                    internal_state.register_hook(
                        lambda grad, idx=iteration: self.iteration_gradient_norms.append(
                            {
                                "iteration": idx,
                                "tensor": "state_update",
                                "grad_l2": float(grad.square().sum().sqrt()),
                            }
                        )
                    )
        prior = self.operator_runtime.prior_forward(
            state_norm,
            mask,
            self.horizons,
            self.prior_params if self.prior_params is not None else self.operator_params,
        )
        got_residual = self.mean_head(hidden)
        residual_scale = torch.exp(self.residual_log_scale).clamp(1e-4, self.residual_scale_max)
        if self.conditional_fusion:
            # Blend the primary correction with the per-day equivalent of the
            # slower head in standardized units, then bound its influence.
            fast, slow = got_residual[:, :, 2], got_residual[:, :, 3]
            combined = .75 * fast + .25 * slow / (3.0 ** .5)
            got_residual = torch.cat([got_residual[:, :, :2], combined.unsqueeze(2),
                                      slow.unsqueeze(2)], dim=2).tanh()
        mu_scaled = self.prior_gate.unsqueeze(0).unsqueeze(0) * prior + residual_scale.unsqueeze(0).unsqueeze(0) * got_residual
        logvar_scaled = torch.clamp(self.logvar_head(hidden), -8.0, 4.0)
        funding_prediction = (
            self.funding_head(hidden).squeeze(-1)
            if hasattr(self, "funding_head")
            else None
        )
        if self.conditional_fusion:
            # Raw signed funding cost is in return units, independent of price scale.
            lag = .65 * state_raw[:, :, 13] + .35 * state_raw[:, :, 14] / 3
            funding_prediction = torch.nan_to_num(lag).clamp(-.003, .003) + .001 * torch.tanh(funding_prediction)
        mu_scaled = mu_scaled * mask[:, :, None].to(mu_scaled.dtype)
        logvar_scaled = logvar_scaled * mask[:, :, None].to(logvar_scaled.dtype)
        self.last_diagnostics = {
            "prior_rms": float(prior.detach().square().mean().sqrt()),
            "got_residual_rms": float(got_residual.detach().square().mean().sqrt()),
            "relation_rms": float(relation.detach().square().mean().sqrt()),
            "node_gate_mean": float(gate.detach().mean()),
            "dynamic_iterations": self.dynamic_iterations,
            "prior_gate": self.prior_gate.detach().cpu().tolist(),
            "residual_scale": residual_scale.detach().cpu().tolist(),
        }
        result = {
            "mu_scaled": mu_scaled,
            "logvar_scaled": logvar_scaled,
            "prior_scaled": prior,
            "got_residual": got_residual,
        }
        if funding_prediction is not None:
            result["funding_prediction"] = funding_prediction
        return result

    def architecture_summary(self) -> dict[str, Any]:
        return {
            "parameters": int(sum(parameter.numel() for parameter in self.parameters())),
            "state_features": self.node_dim,
            "edge_features": self.edge_dim,
            "local_features": self.local_dim,
            "hidden_dim": self.hidden_dim,
            "global_layers": len(self.layers),
            "horizons": self.horizons,
            "operator_sha256": self.program.sha256,
            "operator_contract": self.contract,
        }

