from __future__ import annotations

import argparse
import json
from pathlib import Path

from fingot.operators import OperatorProgram, compile_program
from fingot.utils import read_json, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rejected", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = read_json(args.rejected)
    response = payload["response"]
    value = json.loads(response) if isinstance(response, str) else response
    program = OperatorProgram(
        relation_source=value["relation_source"],
        node_source=value["node_source"],
        description=value.get("description", ""),
        hypothesis=value.get("hypothesis", ""),
        provenance={
            "constructor": "real LLM chat-completions call",
            "salvaged_after_compiler_update": True,
            "source_receipt": str(Path(args.rejected).resolve()),
            "test_feedback_used": False,
            "imported_at": utc_now(),
        },
    )
    contract = compile_program(program)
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

