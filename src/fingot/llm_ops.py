from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import requests

from .features import EDGE_FEATURES, NODE_FEATURES
from .operators import OperatorProgram, compile_program
from .utils import read_json, to_local_path, utc_now, write_json


RELATION_SIGNATURE = (
    "def relation_operator(src_state, dst_state, edge_state, src_code, dst_code, market_state):"
)
NODE_SIGNATURE = (
    "def node_operator(node_state, code_embedding, market_state, edge_summary):"
)


def _extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM response contained no JSON object")
        value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("LLM response must be a JSON object")
    return value


def _auth_key(auth_file: str) -> str:
    path = to_local_path(auth_file)
    if not path.exists():
        raise FileNotFoundError(f"LLM auth file not found: {path}")
    payload = read_json(path)
    key = payload.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY is absent from the auth file")
    return str(key)


def _prompt(config: dict[str, Any], data_stats: dict[str, Any], feedback: dict[str, Any] | None) -> str:
    feedback_text = "No validation round has been supplied yet."
    if feedback:
        feedback_text = json.dumps(feedback, indent=2, ensure_ascii=False)
    return f"""
Construct two pure-PyTorch financial relation operators for a 4-hour
cross-sectional crypto perpetual forecasting task.

The model observes ten assets and a causal 96-bar context of five-minute
bars. Relation operators are not feature concatenation: their outputs are
injected into graph attention bias, attention values, and dynamic Operator
Tokens before the prediction heads.

Node feature order (D=9, raw financial values): {NODE_FEATURES}
Edge feature order (E=7, raw financial values): {EDGE_FEATURES}

Interfaces are fixed:

{RELATION_SIGNATURE}
    # src_state, dst_state: [B,N,9] raw node features
    # edge_state: [B,N,N,7] raw graph features
    # src_code, dst_code: [B,N,6] learned discrete/continuous code embeddings
    # market_state: [B,9] mean raw node state
    # return: [B,N,N,4]

{NODE_SIGNATURE}
    # node_state: [B,N,9] raw node features
    # code_embedding: [B,N,6]
    # market_state: [B,9] mean raw node state
    # edge_summary: [B,N,7] mean over destination nodes
    # return: [B,N,4]

Research directions to consider, but do not merely hard-code all of them:
lead-lag cross-asset effects, market-factor residualization, volatility and
liquidity interaction, regime conditioning, nonlinear relative strength, and
transaction-cost-aware signal damping. Statistical graphs are predictive
associations, not causal claims.

Constraints:
- Use only torch.* calls, arithmetic, indexing, and the supplied arguments.
- No import, loop, recursion, file, network, private attribute, default arg, or
  in-place mutation.
- Use bounded activations or normalization so outputs are finite.
- The final statement must return exactly the required tensor shape.
- These functions are compiled before training. They are not called at every
  live decision; the compiled functions are part of the frozen model.

Train-only data statistics:
{json.dumps(data_stats, indent=2, ensure_ascii=False)}

Prior validation feedback, never test feedback:
{feedback_text}

Return one JSON object with keys:
hypothesis, description, relation_source, node_source.
The two source values must be complete Python function text.
"""


def request_program(
    config: dict[str, Any],
    data_stats: dict[str, Any],
    output_path: Path,
    feedback: dict[str, Any] | None = None,
    max_attempts: int = 2,
) -> OperatorProgram:
    llm = config["llm"]
    key = _auth_key(llm["auth_file"])
    prompt = _prompt(config, data_stats, feedback)
    previous_error = None
    records = []
    for attempt in range(max_attempts):
        active_prompt = prompt
        if previous_error:
            active_prompt += (
                "\nThe previous response failed the shared compiler with: "
                f"{previous_error}. Return corrected complete source functions."
            )
        response = requests.post(
            str(llm["base_url"]).rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": llm["model"],
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a quantitative research compiler. Return JSON only.",
                    },
                    {"role": "user", "content": active_prompt},
                ],
                "temperature": 0.2,
                "max_tokens": int(llm["max_output_tokens"]),
                "reasoning_effort": str(llm.get("reasoning_effort", "low")),
                "response_format": {"type": "json_object"},
            },
            timeout=float(llm["timeout_sec"]),
        )
        response.raise_for_status()
        reply = response.json()
        message = reply.get("choices", [{}])[0].get("message", {})
        content = message.get("content") or ""
        finish_reason = reply.get("choices", [{}])[0].get("finish_reason")
        usage = reply.get("usage", {})
        records.append(
            {
                "at": utc_now(),
                "attempt": attempt + 1,
                "model": reply.get("model"),
                "usage": usage,
                "prompt_chars": len(active_prompt),
                "response_chars": len(content),
                "finish_reason": finish_reason,
            }
        )
        if not content.strip():
            previous_error = (
                "empty final content; "
                f"finish_reason={finish_reason}; usage={json.dumps(usage, ensure_ascii=False)}"
            )
            write_json(
                output_path.parent / f"{output_path.stem}_rejected_{attempt + 1}.json",
                {"error": previous_error, "response": reply, "usage": usage},
            )
            continue
        try:
            value = _extract_json(content)
            program = OperatorProgram(
                relation_source=value["relation_source"],
                node_source=value["node_source"],
                description=value.get("description", ""),
                hypothesis=value.get("hypothesis", ""),
                provenance={
                    "constructor": "real LLM chat-completions call",
                    "model": reply.get("model"),
                    "attempt": attempt + 1,
                    "validation_feedback_used": feedback is not None,
                    "test_feedback_used": False,
                },
            )
            contract = compile_program(program)
        except Exception as exc:
            previous_error = f"{type(exc).__name__}: {exc}"
            write_json(
                output_path.parent / f"{output_path.stem}_rejected_{attempt + 1}.json",
                {"error": previous_error, "response": content, "usage": usage},
            )
            continue
        write_json(
            output_path,
            {
                "program": program.to_dict(),
                "contract": contract,
                "prompt": prompt,
                "response": content,
                "llm_records": records,
            },
        )
        return program
    raise RuntimeError(f"LLM operator construction failed after {max_attempts} attempts: {previous_error}")


def load_program(path: str | Path) -> OperatorProgram:
    payload = read_json(path)
    value = payload["program"] if "program" in payload else payload
    return OperatorProgram.from_dict(value)

