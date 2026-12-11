from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import requests

from .operators import OperatorProgram, compile_program
from .r2_data import EDGE_FEATURES, STATE_FEATURES
from .utils import read_json, to_local_path, utc_now, write_json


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
    value = read_json(path)
    if not value.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is missing")
    return str(value["OPENAI_API_KEY"])


def _prompt(
    config: dict[str, Any],
    stats: dict[str, Any],
    feedback: dict[str, Any] | None,
) -> str:
    feedback_text = json.dumps(feedback, indent=2) if feedback else "No prior economic feedback."
    operator_dim = int(config["model"]["operator_dim"])
    return f"""
Construct a financial Graph Operator Transformer program for daily cross-sectional
long/short crypto perpetual forecasting. The primary prediction is the next
24-hour open-to-open return. Auxiliary horizons are 4, 12 and 72 hours.

The model has 50 assets with a causal mask. Operators receive state normalized
with train-only statistics. The state vector has 29 fields:
{json.dumps(dict(enumerate(STATE_FEATURES)), indent=2)}

The graph has 8 fields:
{json.dumps(dict(enumerate(EDGE_FEATURES)), indent=2)}

Important market evidence from train/development diagnostics:
- Short-horizon momentum and volatility factors do not cover 12 bp one-way costs.
- The initial low-funding/low-volatility hypothesis was rejected by the
  validation feedback in round 1.
- The latest causal factor scan found that positive past 3-day funding
  momentum (state index 14) and high 5-day beta (index 16) were more stable
  across the development windows. The feedback below must take precedence.
- The final portfolio is restricted to the 30 most liquid assets each day.
- The model should use a learnable economic prior plus a GOT residual, not only
  a plain feature concatenation.
 - The staged round6 result improved prediction rank IC but did not beat the
   repaired R2 economics. Do not weaken the discrete representation again.

Construct three safe pure-PyTorch functions:

1. prior_operator(state, mask, params) -> [B,N,4]
   - state: [B,N,29], normalized train-only state
   - mask: [B,N] bool
   - params: learnable coefficient vector
   - Cross-sectionally center each horizon.
   - Use funding_3d (14), funding_7d (15), vol_5d (8),
     market_funding_7d (26), market_vol_5d (25). Beta and liquidity may be
     used only if the preceding development feedback supports them.
   - The prior must encode a real multi-scale funding-carry economic structure
     with one soft state-dependent gate, not just return a feature name.
     Rejected interactions should be removed rather than preserved.

2. relation_operator(src_state, dst_state, edge_state, src_code, dst_code,
   market_state, params) -> [B,N,N,{operator_dim}]
   - Use graph and at least six distinct code channels.
   - Build nonlinear code interactions such as products, differences, ratios
     of bounded terms, or an outer-product summary reduced with mean/sum.
   - Do not mean-pool code embeddings into one scalar.
   - Produce {operator_dim} relation attention bias/value channels.

3. node_operator(node_state, code_embedding, market_state, edge_summary, params)
   -> [B,N,{operator_dim}]
   - Emit {operator_dim} dynamic Operator Token channels.
   - Use at least six code channels and nonlinear code-by-state terms.

params is a trainable vector. Define 24 to 48 initial values in the JSON.
Distribute them across funding gates, multi-scale state interactions,
horizon scales and code-conditioned relation/node channels. Neural training
will update all params.

Constraints:
- Only torch.* calls, arithmetic, indexing and supplied tensors.
- Allowed tensor methods: unsqueeze, squeeze, stack, mean, sum, tanh, sigmoid,
  relu, softplus, clamp, abs, sqrt, permute, reshape, masked_fill.
- No import, loop, recursion, default arg, in-place assignment, file/network,
  dunder or private attribute.
- Respect mask and keep outputs finite.
- Return exactly the declared shapes.

Train-only statistics:
{json.dumps(stats, indent=2)}

Development feedback (never a final test set; feedback may overturn the
initial economic hypothesis):
{feedback_text}

Return JSON with keys:
hypothesis, description, relation_source, node_source, prior_source,
parameter_count, initial_params.
"""


def construct_r2_program(
    config: dict[str, Any],
    output: Path,
    feedback: dict[str, Any] | None = None,
    max_attempts: int = 2,
) -> OperatorProgram:
    stats = read_json(Path(config["paths"]["processed_dir"]) / "stats.json")
    llm = config["llm"]
    key = _auth_key(llm["auth_file"])
    prompt = _prompt(config, stats, feedback)
    previous_error = None
    records = []
    for attempt in range(max_attempts):
        active_prompt = prompt
        if previous_error:
            active_prompt += (
                "\nThe previous program failed the shared operator compiler: "
                f"{previous_error}. Correct all source and return complete JSON."
            )
        response = requests.post(
            str(llm["base_url"]).rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": llm["model"],
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a quantitative operator-program compiler. Return JSON only.",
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
        message = reply["choices"][0].get("message", {})
        content = message.get("content") or ""
        usage = reply.get("usage", {})
        records.append(
            {
                "at": utc_now(),
                "attempt": attempt + 1,
                "model": reply.get("model"),
                "usage": usage,
                "prompt_chars": len(active_prompt),
                "response_chars": len(content),
                "finish_reason": reply["choices"][0].get("finish_reason"),
            }
        )
        try:
            value = _extract_json(content)
            params = [float(x) for x in value["initial_params"]]
            if int(value["parameter_count"]) != len(params):
                raise ValueError("parameter_count must equal len(initial_params)")
            program = OperatorProgram(
                relation_source=value["relation_source"],
                node_source=value["node_source"],
                prior_source=value["prior_source"],
                description=value.get("description", ""),
                hypothesis=value.get("hypothesis", ""),
                parameter_count=len(params),
                initial_params=tuple(params),
                provenance={
                    "constructor": "real LLM chat-completions call",
                    "model": reply.get("model"),
                    "attempt": attempt + 1,
                    "validation_feedback_used": feedback is not None,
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
        except Exception as exc:
            previous_error = f"{type(exc).__name__}: {exc}"
            write_json(
                output.parent / f"{output.stem}_rejected_{attempt + 1}.json",
                {"error": previous_error, "response": reply, "usage": usage},
            )
            continue
        write_json(
            output,
            {
                "program": program.to_dict(),
                "contract": contract,
                "prompt": prompt,
                "response": content,
                "llm_records": records,
            },
        )
        return program
    raise RuntimeError(f"R2 operator construction failed: {previous_error}")

