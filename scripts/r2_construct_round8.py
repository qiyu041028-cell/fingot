from __future__ import annotations

import math
from pathlib import Path

from fingot.operators import OperatorProgram, compile_program
from fingot.r2_data import EDGE_FEATURES, STATE_FEATURES
from fingot.utils import load_config, utc_now, write_json


STATE_IDS = (1, 3, 6, 7, 8, 14, 15, 16, 17, 18, 22, 25)
PARAMETER_COUNT = 4756


RELATION_SOURCE = """def relation_operator(src_state, dst_state, edge_state, src_code, dst_code, market_state, params):
    src_x = torch.stack([src_state[:, :, 1], src_state[:, :, 3], src_state[:, :, 6], src_state[:, :, 7], src_state[:, :, 8], src_state[:, :, 14], src_state[:, :, 15], src_state[:, :, 16], src_state[:, :, 17], src_state[:, :, 18], src_state[:, :, 22], src_state[:, :, 25]], dim=2)
    dst_x = torch.stack([dst_state[:, :, 1], dst_state[:, :, 3], dst_state[:, :, 6], dst_state[:, :, 7], dst_state[:, :, 8], dst_state[:, :, 14], dst_state[:, :, 15], dst_state[:, :, 16], dst_state[:, :, 17], dst_state[:, :, 18], dst_state[:, :, 22], dst_state[:, :, 25]], dim=2)
    uc = params[0:72].reshape(6, 12)
    wa = params[72:1800].reshape(12, 144)
    code_coeff = torch.matmul(src_code, uc)
    condition = torch.matmul(code_coeff, wa).reshape(src_code.shape[0], src_code.shape[1], 12, 12)
    matrix = condition + params[1800:1944].reshape(12, 12)
    src_h = torch.matmul(matrix, src_x.unsqueeze(3)).squeeze(3)
    dst_h = torch.matmul(matrix, dst_x.unsqueeze(3)).squeeze(3)
    bilinear = src_h.unsqueeze(2) * dst_h.unsqueeze(1)
    w2 = params[1944:2136].reshape(12, 16)
    core = torch.matmul(bilinear, w2)
    code_pair = src_code.unsqueeze(2) * dst_code.unsqueeze(1)
    wc = params[2136:2232].reshape(6, 16)
    code_path = torch.matmul(code_pair, wc)
    gates = torch.sigmoid(params[2232:2248])
    edge = edge_state[:, :, :, 0].unsqueeze(3) * params[2248:2264] + edge_state[:, :, :, 3].unsqueeze(3) * params[2264:2280] + edge_state[:, :, :, 6].unsqueeze(3) * params[2280:2296]
    market_path = (market_state[:, 25].unsqueeze(1).unsqueeze(2) - market_state[:, 26].unsqueeze(1).unsqueeze(2)).unsqueeze(3) * params[2296:2312]
    return torch.tanh(core + code_path + gates * edge + market_path)"""


NODE_SOURCE = """def node_operator(node_state, code_embedding, market_state, edge_summary, params):
    x = torch.stack([node_state[:, :, 1], node_state[:, :, 3], node_state[:, :, 6], node_state[:, :, 7], node_state[:, :, 8], node_state[:, :, 14], node_state[:, :, 15], node_state[:, :, 16], node_state[:, :, 17], node_state[:, :, 18], node_state[:, :, 22], node_state[:, :, 25]], dim=2)
    uc = params[2352:2424].reshape(6, 12)
    wa = params[2424:4152].reshape(12, 144)
    code_coeff = torch.matmul(code_embedding, uc)
    matrix = torch.matmul(code_coeff, wa).reshape(code_embedding.shape[0], code_embedding.shape[1], 12, 12) + params[4152:4296].reshape(12, 12)
    hidden = torch.matmul(matrix, x.unsqueeze(3)).squeeze(3)
    w2 = params[4296:4440].reshape(12, 12)
    hidden = torch.tanh(torch.matmul(hidden, w2) + torch.matmul(edge_summary[:, :, 0:8], params[4440:4536].reshape(8, 12)))
    wout = params[4536:4728].reshape(12, 16)
    market_path = (market_state[:, 25].unsqueeze(1) - market_state[:, 26].unsqueeze(1)).unsqueeze(2) * params[4728:4744]
    return torch.tanh(torch.matmul(hidden, wout) + market_path)"""


PRIOR_SOURCE = """def prior_operator(state, mask, params):
    p = params[4744:4756]
    w = mask.unsqueeze(2)
    den = torch.clamp(w.sum(1), min=1.0)
    f3 = state[:, :, 14]
    f7 = state[:, :, 15]
    v5 = state[:, :, 8]
    mf = state[:, :, 26]
    mv = state[:, :, 25]
    beta = state[:, :, 16]
    carry = p[0] * f3 + p[1] * f7 + p[2] * (f7 - f3)
    gate = torch.sigmoid(p[3] + p[4] * beta + p[5] * (f7 - mf))
    carry = gate * carry + (1.0 - gate) * p[10] * (f7 - mf)
    carry = carry - p[11] * (v5 + mv)
    h0 = p[6] * carry
    h1 = p[7] * (carry + p[2] * (f7 - f3))
    h2 = p[8] * (carry + p[1] * f7)
    h3 = p[9] * (carry + p[0] * f3)
    x = torch.stack([h0, h1, h2, h3], dim=2)
    mean = (x * w).sum(1).unsqueeze(1) / den.unsqueeze(1)
    x = (x - mean).masked_fill(mask.unsqueeze(2) == False, 0.0)
    return torch.tanh(x)"""


def main() -> None:
    config = load_config("configs/r2_extended_staged.yaml")
    params = [0.02] * PARAMETER_COUNT
    params[1800 + 0] = 1.0
    params[4040 + 0] = 1.0
    params[4744:4756] = [0.45, 0.65, 0.25, 0.0, 0.15, 0.2, 0.7, 0.85, 1.0, 0.8, 0.1, 0.05]
    program = OperatorProgram(
        relation_source=RELATION_SOURCE,
        node_source=NODE_SOURCE,
        prior_source=PRIOR_SOURCE,
        description="In-session LLM round8 joint operator: code-conditioned 12x12 state matrices, full bilinear state interaction, 16 relation/node channels, and a bounded funding prior.",
        hypothesis="Discrete RVQ tokens should condition a continuous state transform before a full bilinear cross-asset interaction; this preserves code-specific nonlinear geometry instead of collapsing an outer product to a scalar.",
        parameter_count=PARAMETER_COUNT,
        initial_params=tuple(params),
        provenance={
            "constructor": "Codex in-session LLM construction",
            "external_provider_status": 401,
            "deterministic_fallback": False,
            "feedback_artifacts": [
                "artifacts/r2/diagnostics/operator6_loss_audit.json",
                "artifacts/r2/diagnostics/multiwindow_selection.json",
                "artifacts/r2/llm/program_round7_fallback.json",
            ],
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
    output = Path("artifacts/r2/llm/program_round8_insession.json")
    write_json(
        output,
        {
            "created_at": utc_now(),
            "program": program.to_dict(),
            "contract": contract,
            "mathematical_note": "For source code c and state x, A(c)=W_A+W_U(cU), h=A(c)x, then B(h_s,h_d)=W_2(h_s \\odot h_d). This is a full bilinear contraction, not mean(code outer product).",
        },
    )
    print(program.sha256)
    print(contract["status"], contract["relation_shape"], contract["node_shape"], program.parameter_count)


if __name__ == "__main__":
    main()
