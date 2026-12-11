from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import requests

from .r3_operators import DiscreteContinuousOperator, check_operator
from .r2_data import STATE_FEATURES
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
            raise ValueError("LLM response contained no JSON")
        value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("LLM response must be a JSON object")
    return value


def _prompt(
    stats: dict[str, Any],
    feedback: dict[str, Any] | None,
) -> str:
    feedback_text = (
        json.dumps(feedback, indent=2, ensure_ascii=False)
        if feedback
        else "No R3 development feedback yet."
    )
    return f"""
Construct one safe pure-PyTorch discrete-continuous financial operator.

The task predicts 24-hour cross-sectional crypto perpetual returns at the close
of the 23:55 UTC completed bar, with entry at the next 00:00 UTC open. The
portfolio uses the 30 most liquid assets, long 20%, short 20%, 100% gross,
12 bp one-way cost, and realized funding.

State is already normalized with train-only statistics. Its dimensions are:
{json.dumps(dict(enumerate(STATE_FEATURES)), indent=2)}

Inputs and output:

def dc_operator(state, code1_embedding, code2_embedding, existing, mask, params):
    # state: [B,N,29] train-normalized continuous state
    # code1_embedding: [B,N,5] learned RVQ level-1 embedding
    # code2_embedding: [B,N,3] learned RVQ level-2 embedding
    # existing: [B,N] centered R2 funding_3d momentum signal
    # mask: [B,N] bool valid assets
    # params: [K] learnable continuous coefficients
    # return: [B,N] score

Mandatory form:

score = Gate(code1, code2, state) * existing + Composition(code1, code2, state)

Mandatory design:
- Gate and composition must both use separate code1 and code2 embeddings.
- Do not average the two code embeddings into one code.
- Do not average all continuous fields into one scalar.
- Use explicit financial fields: funding_3d index 14, funding_7d index 15,
  vol_5d index 8, vol_20d index 9, beta_5d index 16, liquidity rank index 21,
  market funding index 26, market volatility index 25.
- Gate must be bounded and should remain near 1, not collapse to zero.
- Composition should be a nonlinear, bounded combination with economic intent.
- Respect mask and output exactly [B,N].

Empirical development context:
- R2's centered positive funding_3d signal has positive net returns in only
  6 of 24 months. It is positive in 2026-04/06 and 07/09 but negative in many
  earlier months, so the gate must identify persistence and failure regimes.
- Negative funding_7d and negative vol_20d are more stable across the full
  development history, each positive in about 15 of 24 months.
- Code 2 (level 1) is the most common behavior state; several rare codes have
  unstable signs. Avoid one free independent sign per rare code.

Train-only statistics:
{json.dumps(stats, indent=2, ensure_ascii=False)}

R3 development feedback:
{feedback_text}

Constraints:
- Use only torch.* calls, arithmetic, indexing and supplied tensors.
- Allowed tensor methods: unsqueeze, squeeze, stack, mean, sum, tanh, sigmoid,
  relu, clamp, abs, sqrt, permute, reshape, masked_fill, to.
- No import, loop, recursion, default arg, in-place assignment, network, file,
  private attribute or arbitrary function call.
- Return complete function source and 12-20 numeric initial params.

Return JSON:
hypothesis, description, source, parameter_count, initial_params.
"""


def construct(
    config: dict[str, Any],
    output: Path,
    feedback: dict[str, Any] | None = None,
    max_attempts: int = 2,
) -> DiscreteContinuousOperator:
    processed = Path(config["paths"]["processed_dir"])
    stats = read_json(processed / "stats.json")
    llm = config["llm"]
    auth = read_json(to_local_path(llm["auth_file"]))
    prompt = _prompt(stats, feedback)
    previous_error = None
    for attempt in range(max_attempts):
        active_prompt = prompt
        if previous_error:
            active_prompt += (
                "\nThe previous source failed the shared compiler with: "
                f"{previous_error}. Return a corrected complete function."
            )
        response = requests.post(
            str(llm["base_url"]).rstrip("/") + "/chat/completions",
            headers={
                "Authorization": f"Bearer {auth['OPENAI_API_KEY']}",
                "Content-Type": "application/json",
            },
            json={
                "model": llm["model"],
                "messages": [
                    {
                        "role": "system",
                        "content": "Return one safe PyTorch operator JSON only.",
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
        content = reply["choices"][0].get("message", {}).get("content") or ""
        try:
            value = _extract_json(content)
            params = tuple(float(x) for x in value["initial_params"])
            if int(value["parameter_count"]) != len(params):
                raise ValueError("parameter_count mismatch")
            program = DiscreteContinuousOperator(
                source=value["source"],
                description=value.get("description", ""),
                hypothesis=value.get("hypothesis", ""),
                parameter_count=len(params),
                initial_params=params,
                provenance={
                    "constructor": "real LLM chat-completions call",
                    "model": reply.get("model"),
                    "attempt": attempt + 1,
                    "validation_feedback_used": feedback is not None,
                    "final_holdout_feedback_used": False,
                },
            )
            contract = check_operator(program)
        except Exception as exc:
            previous_error = f"{type(exc).__name__}: {exc}"
            write_json(
                output.parent / f"{output.stem}_rejected_{attempt + 1}.json",
                {"error": previous_error, "response": reply},
            )
            continue
        write_json(
            output,
            {
                "program": program.to_dict(),
                "contract": contract,
                "prompt": prompt,
                "response": content,
            },
        )
        return program
    raise RuntimeError(f"R3 LLM operator failed: {previous_error}")

