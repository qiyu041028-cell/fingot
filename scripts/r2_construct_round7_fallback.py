from __future__ import annotations

import json
from pathlib import Path

from fingot.llm_ops import load_program
from fingot.operators import OperatorProgram, compile_program
from fingot.r2_data import EDGE_FEATURES, STATE_FEATURES
from fingot.utils import load_config, utc_now, write_json


RELATION_SOURCE = """def relation_operator(src_state, dst_state, edge_state, src_code, dst_code, market_state, params):
    s14 = src_state.unsqueeze(2)
    d14 = dst_state.unsqueeze(1)
    e0 = edge_state[:, :, :, 0]
    e1 = edge_state[:, :, :, 1]
    e2 = edge_state[:, :, :, 2]
    e3 = edge_state[:, :, :, 3]
    e4 = edge_state[:, :, :, 4]
    e5 = edge_state[:, :, :, 5]
    e6 = edge_state[:, :, :, 6]
    e7 = edge_state[:, :, :, 7]
    c0 = src_code[:, :, 0].unsqueeze(2) - dst_code[:, :, 0].unsqueeze(1)
    c1 = src_code[:, :, 1].unsqueeze(2) * dst_code[:, :, 1].unsqueeze(1)
    c2 = src_code[:, :, 2].unsqueeze(2) - dst_code[:, :, 2].unsqueeze(1)
    c3 = src_code[:, :, 3].unsqueeze(2) * dst_code[:, :, 3].unsqueeze(1)
    c4 = src_code[:, :, 4].unsqueeze(2) - dst_code[:, :, 4].unsqueeze(1)
    c5 = src_code[:, :, 5].unsqueeze(2) * dst_code[:, :, 5].unsqueeze(1)
    code_matrix = src_code.unsqueeze(3) * dst_code.unsqueeze(2)
    outer_summary = code_matrix.mean(3).mean(2).unsqueeze(2)
    m25 = market_state[:, 25].unsqueeze(1).unsqueeze(2)
    m26 = market_state[:, 26].unsqueeze(1).unsqueeze(2)
    r0 = torch.tanh(params[0] * e0 + params[1] * e3 + params[2] * c0 + params[3] * c1 + params[4] * (s14[:, :, :, 17] - d14[:, :, :, 17]))
    r1 = torch.tanh(params[1] * e1 + params[2] * e4 + params[3] * c1 + params[4] * c2 + params[5] * (s14[:, :, :, 8] - d14[:, :, :, 8]))
    r2 = torch.tanh(params[2] * e2 + params[3] * e5 + params[4] * c2 + params[5] * c3 + params[6] * (s14[:, :, :, 14] - d14[:, :, :, 14]))
    r3 = torch.tanh(params[3] * e6 + params[4] * e7 + params[5] * c3 + params[6] * c0 + params[7] * (m26 + m25))
    r4 = torch.tanh(params[12] * outer_summary + params[13] * c4 * c5 + params[14] * e0 * e3 + params[15] * (s14[:, :, :, 16] - d14[:, :, :, 16]))
    r5 = torch.tanh(params[16] * c5 + params[17] * c4 + params[18] * e1 * e4 + params[19] * (s14[:, :, :, 14] - d14[:, :, :, 14]) * (s14[:, :, :, 8] - d14[:, :, :, 8]))
    r6 = torch.tanh(params[20] * outer_summary * c1 + params[21] * c2 * c3 + params[22] * e2 * e5 + params[23] * (s14[:, :, :, 15] - d14[:, :, :, 15]))
    r7 = torch.tanh(torch.sigmoid(params[24] + params[25] * m26 - params[26] * m25) * (params[27] * c0 * c5 + params[28] * e6 * e7 + params[29] * c3 * c4 + params[30] * outer_summary + params[31] * c1 * c2))
    return torch.stack([r0, r1, r2, r3, r4, r5, r6, r7], dim=3)"""


NODE_SOURCE = """def node_operator(node_state, code_embedding, market_state, edge_summary, params):
    c0 = code_embedding[:, :, 0]
    c1 = code_embedding[:, :, 1]
    c2 = code_embedding[:, :, 2]
    c3 = code_embedding[:, :, 3]
    c4 = code_embedding[:, :, 4]
    c5 = code_embedding[:, :, 5]
    code_matrix = code_embedding.unsqueeze(3) * code_embedding.unsqueeze(2)
    outer_summary = code_matrix.mean(3).mean(2)
    m25 = market_state[:, 25].unsqueeze(1)
    m26 = market_state[:, 26].unsqueeze(1)
    q0 = torch.tanh(params[0] * node_state[:, :, 14] + params[1] * node_state[:, :, 16] + params[2] * c0 + params[3] * c1 + params[4] * edge_summary[:, :, 0] + params[5] * m26)
    q1 = torch.tanh(params[1] * node_state[:, :, 15] + params[2] * node_state[:, :, 8] + params[3] * c1 + params[4] * c2 + params[5] * edge_summary[:, :, 1] + params[6] * m25)
    q2 = torch.tanh(params[2] * node_state[:, :, 17] + params[3] * node_state[:, :, 16] + params[4] * c2 + params[5] * c3 + params[6] * edge_summary[:, :, 2] + params[7] * m26)
    q3 = torch.tanh(params[3] * node_state[:, :, 21] + params[4] * node_state[:, :, 8] + params[5] * (c0 * c2) + params[6] * (c1 - c3) + params[7] * edge_summary[:, :, 3] + params[8] * m25)
    q4 = torch.tanh(params[12] * outer_summary + params[13] * c4 * c5 + params[14] * node_state[:, :, 16] * node_state[:, :, 21] + params[15] * edge_summary[:, :, 4])
    q5 = torch.tanh(params[16] * c4 + params[17] * c5 + params[18] * node_state[:, :, 8] * node_state[:, :, 17] + params[19] * edge_summary[:, :, 5])
    q6 = torch.tanh(params[20] * outer_summary * c1 + params[21] * c2 * c3 + params[22] * node_state[:, :, 15] * node_state[:, :, 14] + params[23] * edge_summary[:, :, 6])
    q7 = torch.tanh(torch.sigmoid(params[24] + params[25] * m26 - params[26] * m25) * (params[27] * c0 * c5 + params[28] * c3 * c4 + params[29] * node_state[:, :, 16] * node_state[:, :, 14] + params[30] * outer_summary + params[31] * c1 * c2))
    return torch.stack([q0, q1, q2, q3, q4, q5, q6, q7], dim=2)"""


def main() -> None:
    config = load_config("configs/r2.yaml")
    source = load_program("artifacts/r2/llm/program_round6.json")
    params = list(source.initial_params) + [
        0.12, -0.08, 0.20, 0.15,
        0.10, 0.18, -0.12, 0.16,
        0.14, -0.10, 0.22, 0.12,
        0.0, 0.10, -0.05, 0.08,
        0.15, 0.12, 0.10, -0.08,
    ]
    program = OperatorProgram(
        relation_source=RELATION_SOURCE,
        node_source=NODE_SOURCE,
        prior_source=source.prior_source,
        description="Deterministic round6 extension: eight relation/node channels, six code channels, bounded outer-product summaries, and a state-adaptive funding prior.",
        hypothesis="Preserve round6 funding experience while adding code-conditioned nonlinear state and relation structure; stochastic LLM construction was blocked by provider authentication.",
        parameter_count=len(params),
        initial_params=tuple(params),
        provenance={
            "constructor": "deterministic_fallback_after_llm_401",
            "base_program": "artifacts/r2/llm/program_round6.json",
            "llm_call_status": 401,
            "validation_feedback_used": True,
            "final_test_feedback_used": False,
        },
    )
    contract = compile_program(
        program,
        state_dim=len(STATE_FEATURES),
        edge_dim=len(EDGE_FEATURES),
        horizons=4,
        operator_dim=int(config["model"]["operator_dim"]),
    )
    output = Path("artifacts/r2/llm/program_round7_fallback.json")
    write_json(
        output,
        {
            "created_at": utc_now(),
            "program": program.to_dict(),
            "contract": contract,
            "note": "Not an LLM-generated program; deterministic fallback after API 401.",
        },
    )
    print(program.sha256)
    print(contract["status"], contract["relation_shape"], contract["node_shape"])


if __name__ == "__main__":
    main()
