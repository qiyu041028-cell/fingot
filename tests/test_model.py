from __future__ import annotations

import json
from pathlib import Path

import torch

from fingot.llm_ops import load_program
from fingot.model import FinancialGraphOperatorTransformer
from fingot.training import load_split


def test_frozen_model_forward_and_backward() -> None:
    tokenizer = json.loads((Path("artifacts/final/tokenizer.json")).read_text(encoding="utf-8"))
    program = load_program("artifacts/final/operator_program.json")
    split = load_split("artifacts/processed/validation.npz")
    model = FinancialGraphOperatorTransformer(
        node_dim=split.x_seq.shape[-1],
        edge_dim=split.graph.shape[-1],
        residual_dim=split.residual.shape[-1],
        codebook_1=int(tokenizer["codebook_1"]),
        codebook_2=int(tokenizer["codebook_2"]),
        program=program,
        hidden_dim=64,
        temporal_layers=1,
        global_layers=2,
        heads=4,
        dropout=0.0,
        operator_dim=4,
    )
    model.eval()
    output = model(
        split.x_seq[:1],
        split.graph[:1],
        split.graph_raw[:1],
        split.state_raw[:1],
        split.code1[:1],
        split.code2[:1],
        split.residual[:1],
    )
    for value in output.values():
        assert torch.isfinite(value).all()
    loss = output["mu_scaled"].square().mean() + output["logvar_scaled"].square().mean()
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )

