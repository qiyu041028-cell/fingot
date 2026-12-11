from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from typing import Any

import torch

from .operators import _validate_source


class R4OperatorRejected(ValueError):
    pass


@dataclass(frozen=True)
class DynamicOperatorBank:
    source: str
    description: str = ""
    hypothesis: str = ""
    channel_names: tuple[str, ...] = ()
    parameter_count: int = 0
    initial_params: tuple[float, ...] = ()
    provenance: dict[str, Any] | None = None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "description": self.description,
            "hypothesis": self.hypothesis,
            "channel_names": list(self.channel_names),
            "parameter_count": self.parameter_count,
            "initial_params": list(self.initial_params),
            "provenance": self.provenance or {},
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DynamicOperatorBank":
        return cls(
            source=value["source"],
            description=value.get("description", ""),
            hypothesis=value.get("hypothesis", ""),
            channel_names=tuple(value.get("channel_names", [])),
            parameter_count=int(value.get("parameter_count", 0)),
            initial_params=tuple(float(x) for x in value.get("initial_params", [])),
            provenance=value.get("provenance", {}),
        )


class CompiledOperatorBank:
    def __init__(self, program: DynamicOperatorBank, channels: int = 4) -> None:
        self.program = program
        self.channels = int(channels)
        _validate_source(
            program.source,
            "dc_bank",
            [
                "state",
                "code1_embedding",
                "code2_embedding",
                "existing",
                "feedback",
                "mask",
                "params",
            ],
            max_nodes=1000,
        )
        namespace = {"torch": torch, "__builtins__": {"__import__": __import__}}
        exec(compile(program.source, "<FinGOT-R4>", "exec"), namespace)
        self.function = namespace["dc_bank"]
        if program.parameter_count != len(program.initial_params):
            raise R4OperatorRejected(
                "parameter_count must equal len(initial_params)"
            )

    def forward(
        self,
        state: torch.Tensor,
        code1_embedding: torch.Tensor,
        code2_embedding: torch.Tensor,
        existing: torch.Tensor,
        feedback: torch.Tensor,
        mask: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if params is None and self.program.parameter_count:
            params = torch.tensor(
                self.program.initial_params,
                dtype=state.dtype,
                device=state.device,
            )
        elif params is None:
            params = torch.empty(0, dtype=state.dtype, device=state.device)
        output = self.function(
            state,
            code1_embedding,
            code2_embedding,
            existing,
            feedback,
            mask,
            params,
        )
        expected = (state.shape[0], state.shape[1], self.channels)
        if not isinstance(output, torch.Tensor):
            raise R4OperatorRejected("dc_bank must return a tensor")
        if tuple(output.shape) != expected:
            raise R4OperatorRejected(
                f"dc_bank returned {tuple(output.shape)}, expected {expected}"
            )
        if not torch.isfinite(output).all():
            raise R4OperatorRejected("dc_bank returned nonfinite values")
        if float(output.detach().abs().max()) > 1e4:
            raise R4OperatorRejected("dc_bank exceeded numerical bound")
        return output


def check_operator(
    program: DynamicOperatorBank,
    state_dim: int = 29,
    feedback_dim: int = 8,
) -> dict[str, Any]:
    compiled = CompiledOperatorBank(program)
    batch, nodes = 2, 7
    state = torch.randn(batch, nodes, state_dim, requires_grad=True)
    code1 = torch.randn(batch, nodes, 5, requires_grad=True)
    code2 = torch.randn(batch, nodes, 3, requires_grad=True)
    existing = torch.randn(batch, nodes, requires_grad=True)
    feedback = torch.randn(batch, nodes, 4, feedback_dim, requires_grad=True)
    mask = torch.ones(batch, nodes, dtype=torch.bool)
    output = compiled.forward(
        state,
        code1,
        code2,
        existing,
        feedback,
        mask,
    )
    output.mean().backward()
    if output.grad_fn is None:
        raise R4OperatorRejected("dc_bank is detached from autograd")
    channel_std = output.detach().std(dim=(0, 1))
    return {
        "status": "PASS",
        "sha256": program.sha256,
        "nodes": len(list(ast.walk(ast.parse(program.source)))),
        "shape": list(output.shape),
        "channel_rms": output.detach().square().mean(dim=(0, 1)).sqrt().tolist(),
        "channel_std": channel_std.tolist(),
        "saturated_fraction": float(
            (output.detach().abs() > 0.95).float().mean()
        ),
        "state_grad": float(state.grad.abs().max()),
        "code1_grad": float(code1.grad.abs().max()),
        "code2_grad": float(code2.grad.abs().max()),
        "feedback_grad": float(feedback.grad.abs().max()),
    }

