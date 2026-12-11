from __future__ import annotations

import pytest

from fingot.llm_ops import load_program
from fingot.operators import OperatorProgram, OperatorRejected, compile_program


def test_frozen_operator_contract_passes() -> None:
    program = load_program("artifacts/final/operator_program.json")
    contract = compile_program(program)
    assert contract["status"] == "PASS"
    assert contract["relation_shape"] == [2, 5, 5, 4]
    assert contract["node_shape"] == [2, 5, 4]


def test_import_is_rejected() -> None:
    program = OperatorProgram(
        relation_source="def relation_operator(src_state, dst_state, edge_state, src_code, dst_code, market_state):\n    import os\n    return src_state[..., :4]\n",
        node_source="def node_operator(node_state, code_embedding, market_state, edge_summary):\n    return node_state[..., :4]\n",
    )
    with pytest.raises(OperatorRejected):
        compile_program(program)


def test_nonfinite_operator_is_rejected() -> None:
    program = OperatorProgram(
        relation_source=(
            "def relation_operator(src_state, dst_state, edge_state, src_code, dst_code, market_state):\n"
            "    return torch.full_like(src_state.unsqueeze(2).expand(-1, -1, src_state.shape[1], -1)[..., :4], 1e309)\n"
        ),
        node_source=(
            "def node_operator(node_state, code_embedding, market_state, edge_summary):\n"
            "    return node_state[..., :4]\n"
        ),
    )
    with pytest.raises(OperatorRejected):
        compile_program(program)

