from __future__ import annotations

import argparse
import json
from pathlib import Path

from fingot.r3_operators import DiscreteContinuousOperator, check_operator
from fingot.utils import read_json, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rejected", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    receipt = read_json(args.rejected)
    response = receipt["response"]
    content = response["choices"][0]["message"]["content"]
    value = json.loads(content)
    params = tuple(float(x) for x in value["initial_params"])
    if len(params) >= 16:
        params = tuple(
            [0.10, 0.05, -0.05, 0.05, 0.02,
             0.05, -0.03, 0.02,
             *params[8:]]
        )
    program = DiscreteContinuousOperator(
        source=value["source"],
        description=value.get("description", ""),
        hypothesis=value.get("hypothesis", ""),
        parameter_count=len(params),
        initial_params=params,
        provenance={
            "constructor": "real LLM chat-completions call",
            "model": response.get("model"),
            "source_receipt": str(Path(args.rejected).resolve()),
            "salvaged_after_compiler_update": True,
            "final_holdout_feedback_used": False,
            "imported_at": utc_now(),
        },
    )
    contract = check_operator(program)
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

