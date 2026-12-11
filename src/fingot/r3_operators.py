from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from typing import Any

import torch

from .operators import SAFE_TENSOR_METHODS, _validate_source


class R3OperatorRejected(ValueError):
    pass


@dataclass(frozen=True)
class DiscreteContinuousOperator:
    source: str
    description: str = ""
    hypothesis: str = ""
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
            "parameter_count": self.parameter_count,
            "initial_params": list(self.initial_params),
            "provenance": self.provenance or {},
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DiscreteContinuousOperator":
        return cls(
            source=value["source"],
            description=value.get("description", ""),
            hypothesis=value.get("hypothesis", ""),
            parameter_count=int(value.get("parameter_count", 0)),
            initial_params=tuple(float(x) for x in value.get("initial_params", [])),
            provenance=value.get("provenance", {}),
        )


class CompiledDiscreteContinuousOperator:
    def __init__(self, program: DiscreteContinuousOperator) -> None:
        self.program = program
        _validate_source(
            program.source,
            "dc_operator",
            [
                "state",
                "code1_embedding",
                "code2_embedding",
                "existing",
                "mask",
                "params",
            ],
            max_nodes=900,
        )
        namespace = {"torch": torch, "__builtins__": {"__import__": __import__}}
        exec(compile(program.source, "<FinGOT-R3>", "exec"), namespace)
        self.function = namespace["dc_operator"]
        if program.parameter_count != len(program.initial_params):
            raise R3OperatorRejected("parameter_count must equal len(initial_params)")

    def forward(
        self,
        state: torch.Tensor,
        code1_embedding: torch.Tensor,
        code2_embedding: torch.Tensor,
        existing: torch.Tensor,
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
            mask,
            params,
        )
        if not isinstance(output, torch.Tensor):
            raise R3OperatorRejected("dc_operator must return a tensor")
        expected = (state.shape[0], state.shape[1])
        if tuple(output.shape) != expected:
            raise R3OperatorRejected(
                f"dc_operator returned {tuple(output.shape)}, expected {expected}"
            )
        if not torch.isfinite(output).all():
            raise R3OperatorRejected("dc_operator returned nonfinite values")
        if float(output.detach().abs().max()) > 1e4:
            raise R3OperatorRejected("dc_operator exceeded numerical bound")
        return output


def check_operator(program: DiscreteContinuousOperator) -> dict[str, Any]:
    compiled = CompiledDiscreteContinuousOperator(program)
    batch, nodes, state_dim = 2, 7, 29
    state = torch.randn(batch, nodes, state_dim, requires_grad=True)
    code1 = torch.randn(batch, nodes, 5, requires_grad=True)
    code2 = torch.randn(batch, nodes, 3, requires_grad=True)
    existing = torch.randn(batch, nodes, requires_grad=True)
    mask = torch.ones(batch, nodes, dtype=torch.bool)
    output = compiled.forward(state, code1, code2, existing, mask)
    output.mean().backward()
    if output.grad_fn is None:
        raise R3OperatorRejected("dc_operator is detached from autograd")
    return {
        "status": "PASS",
        "sha256": program.sha256,
        "nodes": len(list(ast.walk(ast.parse(program.source)))),
        "shape": list(output.shape),
        "output_rms": float(output.detach().square().mean().sqrt()),
        "output_saturated_fraction": float(
            (output.detach().abs() > 0.95).float().mean()
        ),
        "state_grad": float(state.grad.abs().max()),
        "code1_grad": float(code1.grad.abs().max()),
        "code2_grad": float(code2.grad.abs().max()),
    }

