"""Tool-using claim agent.

The model sees the public case. It may call the fold, and it must submit the
decision that will be scored. Gold labels are not in the prompt.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

from .gold import adjudicate
from .live import (
    _prediction,
    _relabel,
    _unreadable,
    case_view,
    classify_schema,
    decision_rule,
    decision_schema,
)
from .model import Case, Prediction
from .policy import POLICIES, Policy
from .score import Score, score_case

MAX_TURNS = 6


class ToolClient(Protocol):
    def tool_turn(self, *, system: str, messages: list[dict], tools: list[dict]) -> list[dict]: ...


@dataclass(frozen=True)
class AgentRun:
    prediction: Prediction
    score: Score
    called_fold: bool
    submitted: bool
    turns: int


def agent_system(policy: Policy) -> str:
    return f"""\
You decide one {policy.sector} repair claim.
The case in the user message has no gold category and no gold component.
You may call apply_fold with one category and one component for every line. That tool returns the decision the certificate computes from your labels.
You must finish by calling submit_decision. The object you submit is the decision that will be scored.
You may submit the fold result, or a decision you computed yourself.
Copy every line index and every gross_cents value. Do not add or drop a line.
"""


def agent_tools(policy: Policy) -> list[dict]:
    return [
        {
            "name": "apply_fold",
            "description": "Compute the certificate decision from category and component labels.",
            "input_schema": classify_schema(policy),
        },
        {
            "name": "submit_decision",
            "description": "Submit the decision that will be scored.",
            "input_schema": decision_schema(),
        },
    ]


def run_agent(case: Case, client: ToolClient) -> AgentRun:
    gold = adjudicate(case)
    if case.missing_file:
        prediction = gold
        return AgentRun(prediction, score_case("agent", prediction, gold), False, True, 0)
    policy = POLICIES[case.policy_id]
    messages: list[dict[str, Any]] = [{"role": "user", "content": _user_prompt(case)}]
    called_fold = False
    submitted: Prediction | None = None
    turns = 0
    try:
        for turns in range(1, MAX_TURNS + 1):
            blocks = client.tool_turn(
                system=agent_system(policy),
                messages=messages,
                tools=agent_tools(policy),
            )
            messages.append({"role": "assistant", "content": blocks})
            tool_results = []
            for block in blocks:
                if block.get("type") != "tool_use":
                    continue
                name = block.get("name")
                payload = block.get("input") or {}
                if name == "apply_fold":
                    called_fold = True
                    labeled = _relabel(case, payload)
                    result = adjudicate(labeled).as_dict()
                    result.pop("readable", None)
                elif name == "submit_decision":
                    submitted = _prediction(case, payload)
                    result = {"accepted": True}
                else:
                    result = {"error": f"unknown tool {name}"}
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.get("id"),
                        "content": json.dumps(result),
                    }
                )
            if submitted is not None:
                break
            if not tool_results:
                raise ValueError("agent returned no tool call")
            messages.append({"role": "user", "content": tool_results})
        if submitted is None:
            raise ValueError("agent did not submit a decision")
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        submitted = _unreadable(case, str(exc))
    return AgentRun(submitted, score_case("agent", submitted, gold), called_fold, submitted.readable, turns)


def _user_prompt(case: Case) -> str:
    policy = POLICIES[case.policy_id]
    clauses = "\n\n".join(f"{clause['id']} {clause['title']}\n{clause['text']}" for clause in policy.clauses)
    payload = json.dumps(case_view(case), indent=2)
    return f"{clauses}\n\nDecision rule\n{decision_rule(policy)}\n\nCase\n{payload}"
