from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from typing import Any

import torch


class OperatorRejected(ValueError):
    pass


ALLOWED_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Tuple,
    ast.List,
    ast.IfExp,
    ast.keyword,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Invert,
    ast.And,
    ast.Or,
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.Eq,
    ast.NotEq,
)

SAFE_TENSOR_METHODS = {
    "abs",
    "clamp",
    "clone",
    "detach",
    "double",
    "exp",
    "float",
    "flatten",
    "log",
    "logical_not",
    "masked_fill",
    "mean",
    "nan_to_num",
    "permute",
    "relu",
    "reshape",
    "sigmoid",
    "softmax",
    "softplus",
    "sqrt",
    "squeeze",
    "sum",
    "tanh",
    "to",
    "transpose",
    "unsqueeze",
    "where",
    "view",
}


def _validate_source(source: str, function_name: str, arguments: list[str], max_nodes: int = 700) -> ast.FunctionDef:
    if not isinstance(source, str) or len(source) > 12000:
        raise OperatorRejected("operator source must be a string shorter than 12 KiB")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise OperatorRejected(f"syntax error: {exc}") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise OperatorRejected("source must contain exactly one function definition")
    function = tree.body[0]
    if function.name != function_name:
        raise OperatorRejected(f"function must be named {function_name}")
    if function.decorator_list or function.returns is not None:
        raise OperatorRejected("decorators and return annotations are not allowed")
    if [argument.arg for argument in function.args.args] != arguments:
        raise OperatorRejected(f"arguments must be exactly {arguments}")
    if function.args.defaults or function.args.kw_defaults or function.args.vararg or function.args.kwarg:
        raise OperatorRejected("default, variadic and keyword arguments are not allowed")
    if len(list(ast.walk(function))) > max_nodes:
        raise OperatorRejected(f"AST node budget exceeded: {max_nodes}")
    for node in ast.walk(function):
        if not isinstance(node, ALLOWED_NODES):
            raise OperatorRejected(f"unsupported syntax node: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise OperatorRejected("private attribute access is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise OperatorRejected("dunder names are not allowed")
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, (ast.Attribute, ast.Name)):
            raise OperatorRejected("call target must be a torch function")
        if isinstance(node.func, ast.Name):
            raise OperatorRejected("bare function calls are not allowed")
        root = node.func.value
        while isinstance(root, ast.Attribute):
            root = root.value
        is_torch_call = isinstance(root, ast.Name) and root.id == "torch"
        if not is_torch_call and node.func.attr not in SAFE_TENSOR_METHODS:
            raise OperatorRejected(f"unsupported method call: {node.func.attr}")
        if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("_"):
            raise OperatorRejected("private torch methods are not allowed")
    body = function.body
    if not body or not isinstance(body[-1], ast.Return):
        raise OperatorRejected("function must end with a return statement")
    if any(isinstance(node, ast.Return) for node in ast.walk(function) if node is not body[-1]):
        raise OperatorRejected("early returns are not allowed")
    return function


def _compile(source: str, function_name: str, arguments: list[str], max_nodes: int = 700):
    _validate_source(source, function_name, arguments, max_nodes=max_nodes)
    # PyTorch's Python dispatch path requires a real __import__ hook even when
    # the operator itself is not allowed to call import or dunder names.
    namespace: dict[str, Any] = {
        "torch": torch,
        "__builtins__": {"__import__": __import__},
    }
    exec(compile(source, f"<FinGOT:{function_name}>", "exec"), namespace)
    return namespace[function_name]


@dataclass(frozen=True)
class OperatorProgram:
    relation_source: str
    node_source: str
    prior_source: str = ""
    description: str = ""
    hypothesis: str = ""
    provenance: dict[str, Any] | None = None
    parameter_count: int = 0
    initial_params: tuple[float, ...] = ()
    prior_params: tuple[float, ...] = ()

    @property
    def sha256(self) -> str:
        content = (
            self.relation_source
            + "\n---\n"
            + self.node_source
            + "\n---\n"
            + self.prior_source
        ).encode("utf-8")
        return hashlib.sha256(content).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation_source": self.relation_source,
            "node_source": self.node_source,
            "prior_source": self.prior_source,
            "description": self.description,
            "hypothesis": self.hypothesis,
            "provenance": self.provenance or {},
            "parameter_count": self.parameter_count,
            "initial_params": list(self.initial_params),
            "prior_params": list(self.prior_params),
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OperatorProgram":
        return cls(
            relation_source=value["relation_source"],
            node_source=value["node_source"],
            prior_source=value.get("prior_source", ""),
            description=value.get("description", ""),
            hypothesis=value.get("hypothesis", ""),
            provenance=value.get("provenance", {}),
            parameter_count=int(value.get("parameter_count", 0)),
            initial_params=tuple(float(x) for x in value.get("initial_params", [])),
            prior_params=tuple(float(x) for x in value.get("prior_params", [])),
        )


class CompiledOperatorProgram:
    def __init__(self, program: OperatorProgram):
        self.program = program
        relation_arguments = [
            "src_state",
            "dst_state",
            "edge_state",
            "src_code",
            "dst_code",
            "market_state",
        ]
        node_arguments = [
            "node_state",
            "code_embedding",
            "market_state",
            "edge_summary",
        ]
        if program.parameter_count > 0:
            relation_arguments.append("params")
            node_arguments.append("params")
        self.relation = _compile(
            program.relation_source,
            "relation_operator",
            relation_arguments,
            max_nodes=1200,
        )
        self.node = _compile(
            program.node_source,
            "node_operator",
            node_arguments,
            max_nodes=1000,
        )
        self.prior = None
        if program.prior_source:
            prior_arguments = ["state", "mask"]
            if program.parameter_count > 0:
                prior_arguments.append("params")
            self.prior = _compile(program.prior_source, "prior_operator", prior_arguments)
        if program.parameter_count != len(program.initial_params):
            raise OperatorRejected("parameter_count must match initial_params")

    @staticmethod
    def _check_output(output: torch.Tensor, shape: tuple[int, ...], label: str) -> torch.Tensor:
        if not isinstance(output, torch.Tensor):
            raise OperatorRejected(f"{label} must return a tensor")
        if tuple(output.shape) != shape:
            raise OperatorRejected(f"{label} returned {tuple(output.shape)}, expected {shape}")
        if not torch.isfinite(output).all():
            raise OperatorRejected(f"{label} returned nonfinite values")
        if float(output.detach().abs().max()) > 1e4:
            raise OperatorRejected(f"{label} exceeded numerical stability bound")
        return output

    def relation_forward(
        self,
        src_state: torch.Tensor,
        dst_state: torch.Tensor,
        edge_state: torch.Tensor,
        src_code: torch.Tensor,
        dst_code: torch.Tensor,
        market_state: torch.Tensor,
        operator_dim: int,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.program.parameter_count:
            if params is None:
                raise OperatorRejected("relation_operator requires learnable params")
            output = self.relation(
                src_state,
                dst_state,
                edge_state,
                src_code,
                dst_code,
                market_state,
                params,
            )
        else:
            output = self.relation(
                src_state,
                dst_state,
                edge_state,
                src_code,
                dst_code,
                market_state,
            )
        expected = (src_state.shape[0], src_state.shape[1], src_state.shape[1], operator_dim)
        return self._check_output(output, expected, "relation_operator")

    def node_forward(
        self,
        node_state: torch.Tensor,
        code_embedding: torch.Tensor,
        market_state: torch.Tensor,
        edge_summary: torch.Tensor,
        operator_dim: int,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.program.parameter_count:
            if params is None:
                raise OperatorRejected("node_operator requires learnable params")
            output = self.node(
                node_state,
                code_embedding,
                market_state,
                edge_summary,
                params,
            )
        else:
            output = self.node(
                node_state,
                code_embedding,
                market_state,
                edge_summary,
            )
        expected = (node_state.shape[0], node_state.shape[1], operator_dim)
        return self._check_output(output, expected, "node_operator")

    def prior_forward(
        self,
        state: torch.Tensor,
        mask: torch.Tensor,
        horizons: int,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.prior is None:
            raise OperatorRejected("operator program has no prior_operator")
        if self.program.parameter_count:
            if params is None:
                raise OperatorRejected("prior_operator requires learnable params")
            output = self.prior(state, mask, params)
        else:
            output = self.prior(state, mask)
        expected = (state.shape[0], state.shape[1], int(horizons))
        return self._check_output(output, expected, "prior_operator")


def compile_program(
    program: OperatorProgram,
    device: str = "cpu",
    state_dim: int = 9,
    edge_dim: int = 7,
    horizons: int = 4,
    operator_dim: int = 4,
) -> dict[str, Any]:
    compiled = CompiledOperatorProgram(program)
    batch, nodes = 2, 5
    code_dim = 6
    src = torch.randn(batch, nodes, state_dim, device=device, requires_grad=True)
    dst = torch.randn(batch, nodes, state_dim, device=device, requires_grad=True)
    edge = torch.randn(batch, nodes, nodes, edge_dim, device=device, requires_grad=True)
    src_code = torch.randn(batch, nodes, code_dim, device=device, requires_grad=True)
    dst_code = torch.randn(batch, nodes, code_dim, device=device, requires_grad=True)
    market = torch.randn(batch, state_dim, device=device, requires_grad=True)
    edge_summary = torch.randn(batch, nodes, edge_dim, device=device, requires_grad=True)
    params = None
    prior = None
    if program.parameter_count:
        params = torch.tensor(program.initial_params, device=device, dtype=src.dtype, requires_grad=True)
    relation = compiled.relation_forward(src, dst, edge, src_code, dst_code, market, operator_dim, params)
    node = compiled.node_forward(src, src_code, market, edge_summary, operator_dim, params)
    if program.prior_source:
        if program.prior_params:
            prior_params = torch.tensor(
                program.prior_params,
                device=device,
                dtype=src.dtype,
                requires_grad=True,
            )
        else:
            prior_params = params
        prior = compiled.prior_forward(
            src,
            torch.ones(batch, nodes, device=device, dtype=torch.bool),
            horizons,
            prior_params,
        )
    loss = relation.mean() + node.mean()
    if prior is not None:
        loss = loss + prior.mean()
    loss.backward()
    if relation.grad_fn is None or node.grad_fn is None:
        raise OperatorRejected("operator output is detached from the autograd graph")
    return {
        "status": "PASS",
        "sha256": program.sha256,
        "relation_nodes": len(list(ast.walk(ast.parse(program.relation_source)))),
        "node_nodes": len(list(ast.walk(ast.parse(program.node_source)))),
        "relation_shape": list(relation.shape),
        "node_shape": list(node.shape),
        "relation_rms": float(relation.detach().square().mean().sqrt()),
        "node_rms": float(node.detach().square().mean().sqrt()),
        "prior_shape": list(prior.shape) if prior is not None else None,
        "prior_rms": float(prior.detach().square().mean().sqrt()) if prior is not None else None,
    }

