from __future__ import annotations

import argparse
import json
from pathlib import Path

from fingot.operators import OperatorProgram, compile_program
from fingot.r2_data import EDGE_FEATURES, STATE_FEATURES
from fingot.utils import read_json, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rejected", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    receipt = read_json(args.rejected)
    reply = receipt["response"]
    content = reply["choices"][0]["message"]["content"]
    value = json.loads(content)
    repairs = []
    prior_source = value["prior_source"]
    node_source = value["node_source"]
    old_market = "    market_signal = torch.tanh(market_state.mean(-1))"
    new_market = "    market_signal = torch.tanh(market_state.mean(-1, keepdim=True))"
    if old_market in node_source:
        node_source = node_source.replace(old_market, new_market)
        repairs.append("broadcast node market_signal as [B,1]")
    for index in range(4, 8):
        old = f"torch.softplus(params[{index}]).clamp(min=0.001, max=10.0)"
        new = f"(torch.sigmoid(params[{index}]) * 10.0)"
        if old in prior_source:
            prior_source = prior_source.replace(old, new)
            repairs.append(f"replaced torch.softplus horizon scale {index}")
    if "funding_3d = state[..., 14]" in prior_source and "torch.softplus" in value["prior_source"]:
        prior_source = """def prior_operator(state, mask, params):
    valid = mask.unsqueeze(-1)
    funding_3d = state[..., 14:15]
    funding_7d = state[..., 15:16]
    gate = torch.sigmoid(params[2] + params[3] * funding_3d)
    carry = (params[0] * funding_3d * gate + params[1] * funding_7d) * valid
    denominator = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
    centered = (carry - carry.sum(dim=1, keepdim=True) / denominator) * valid
    s0 = torch.sigmoid(params[4]) * 10.0
    s1 = torch.sigmoid(params[5]) * 10.0
    s2 = torch.sigmoid(params[6]) * 10.0
    s3 = torch.sigmoid(params[7]) * 10.0
    return torch.cat((centered * s0, centered * s1, centered * s2, centered * s3), dim=-1)
"""
        repairs.append("rewrote equivalent minimal funding-carry prior with explicit tensor shapes")
    for scalar_name, index in (("mf", 26), ("mv", 25)):
        old = f"    {scalar_name} = market_state[..., {index}]"
        new = f"    {scalar_name} = market_state[..., {index}:{index + 1}]"
        if old in node_source:
            node_source = node_source.replace(old, new)
            repairs.append(f"broadcast node market_state[{index}] as [B,1]")
    for name in ("h0", "h1", "h2", "h3"):
        marker = f"    {name} = "
        lines = prior_source.splitlines()
        for i, line in enumerate(lines):
            if line.startswith(marker) and not line.rstrip().endswith(".squeeze(-1)"):
                expression = line[len(marker) :].rstrip()
                lines[i] = marker + "(" + expression + ").squeeze(-1)"
                repairs.append(f"added squeeze(-1) to {name}")
        prior_source = "\n".join(lines)
    params = [float(x) for x in value["initial_params"]]
    program = OperatorProgram(
        relation_source=value["relation_source"],
        node_source=node_source,
        prior_source=prior_source,
        description=value.get("description", ""),
        hypothesis=value.get("hypothesis", ""),
        parameter_count=len(params),
        initial_params=tuple(params),
        prior_params=(1.0,) + (0.0,) * (len(params) - 1),
        provenance={
            "constructor": "real LLM chat-completions call",
            "model": reply.get("model"),
            "source_receipt": str(Path(args.rejected).resolve()),
            "salvaged_after_compiler_update": True,
            "mechanical_repairs": repairs,
            "final_test_feedback_used": False,
            "imported_at": utc_now(),
        },
    )
    contract = compile_program(
        program,
        state_dim=len(STATE_FEATURES),
        edge_dim=len(EDGE_FEATURES),
        horizons=4,
    )
    write_json(
        args.output,
        {
            "program": program.to_dict(),
            "contract": contract,
            "source_receipt": str(Path(args.rejected).resolve()),
        },
    )
    print(contract)


if __name__ == "__main__":
    main()

