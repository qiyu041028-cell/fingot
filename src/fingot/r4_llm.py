from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import requests

from .r2_data import STATE_FEATURES
from .r4_data import CHANNEL_NAMES, FEEDBACK_FEATURES
from .r4_operators import DynamicOperatorBank, check_operator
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


def _prompt(feedback: dict[str, Any] | None) -> str:
    feedback_text = (
        json.dumps(feedback, indent=2, ensure_ascii=False)
        if feedback
        else "No R4-specific feedback yet."
    )
    return f"""
Construct one safe multidimensional PyTorch financial Operator Bank.

The architecture is:
LLM operator bank -> discrete-continuous Operator Tokens -> local temporal
Transformer -> global Operator-Conditioned Transformer -> dynamic operator
directions, mixture weights and exposure.

The task forecasts the next 24-hour open-to-open cross-sectional return on
50 crypto perpetuals. Entry is the next 00:00 UTC open after a completed
23:55 UTC bar. Portfolio uses top 30 liquidity, 20% long/short, 12 bp one-way
total cost and actual realized funding.

Function contract:

def dc_bank(state, code1_embedding, code2_embedding, existing, feedback,
            mask, params):
    # state: [B,N,29] train-normalized multi-scale state
    # code1_embedding: [B,N,5] level-1 RVQ embedding
    # code2_embedding: [B,N,3] level-2 RVQ embedding
    # existing: [B,N] centered R2 funding_3d momentum
    # feedback: [B,N,4,8] causal matured Operator feedback
    # mask: [B,N]
    # params: learnable vector
    # return: [B,N,4], one signed score per operator channel

State fields:
{json.dumps(dict(enumerate(STATE_FEATURES)), indent=2)}

Feedback fields per channel:
{json.dumps(dict(enumerate(FEEDBACK_FEATURES)), indent=2)}

Required operator channels:
1. Adaptive funding momentum: may change direction/strength with behavior
   tokens and matured feedback. This preserves the R2 economic knowledge but
   does not assume positive funding is always good.
2. Funding/liquidity carry-reversal: nonlinear relation between funding,
   volatility, liquidity and persistence.
3. Price behavior: trend, reversal or calm-risk interaction selected through
   level-1 and level-2 RVQ states.
4. Relative risk/opportunity: beta, volatility, liquidity and relative
   strength interaction.

You may design the formulas, nonlinearities and interactions. Each channel must
be economically interpretable and use separate code1 and code2 embeddings
where conditioning is needed. Do not simply copy the descriptive names; write
real mathematics.

Key R3 evidence:
- The fixed positive funding prior failed in the 2026-10/12 independent period.
- Transformer residual alone had positive independent IC but aggregate costs
  erased its gross edge.
- The operator directions must therefore be dynamic and cost-aware.

All R4 results are retrospective development unless future unseen data is
added. The feedback below is for operator design, not a final test:
{feedback_text}

Constraints:
- pure PyTorch only; no import, loop, recursion, default args, in-place
  mutation, file/network access, private attributes or arbitrary calls.
- Allowed: torch.*, arithmetic, indexing, tensor methods unsqueeze, squeeze,
  stack, mean, sum, tanh, sigmoid, relu, clamp, abs, sqrt, permute, reshape,
  masked_fill, to.
- Respect mask. Return exactly [B,N,4].
- Provide 16-28 learnable initial coefficients.

Return JSON:
hypothesis, description, source, channel_names, parameter_count,
initial_params.
"""


def construct(
    config: dict[str, Any],
    output: Path,
    feedback: dict[str, Any] | None = None,
    max_attempts: int = 2,
) -> DynamicOperatorBank:
    llm = config["llm"]
    auth = read_json(to_local_path(llm["auth_file"]))
    prompt = _prompt(feedback)
    previous_error = None
    for attempt in range(max_attempts):
        active_prompt = prompt
        if previous_error:
            active_prompt += (
                "\nPrevious source failed the shared compiler with "
                f"{previous_error}. Return corrected complete JSON."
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
                        "content": "Return one safe multidimensional PyTorch operator JSON.",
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
            program = DynamicOperatorBank(
                source=value["source"],
                description=value.get("description", ""),
                hypothesis=value.get("hypothesis", ""),
                channel_names=CHANNEL_NAMES,
                parameter_count=len(params),
                initial_params=params,
                provenance={
                    "constructor": "real LLM chat-completions call",
                    "model": reply.get("model"),
                    "attempt": attempt + 1,
                    "feedback_used": feedback is not None,
                    "final_test_feedback_used": False,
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
    raise RuntimeError(f"R4 operator construction failed: {previous_error}")

