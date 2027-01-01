"""Two model arms over the same case view and the same decision rule.

classify_only returns category and component. The gold fold emits the decision.
full_decision returns the decision itself and is not repaired here.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .arms import repair
from .cases import benchmark_cases
from .gold import adjudicate
from .model import Case, Line, LineDecision, Prediction
from .policy import POLICIES, ROUTES, STATUSES, Policy
from .score import Score, score_case

DEFAULT_MODEL = "claude-haiku-4-5"


def load_env(path: Path | None = None) -> None:
    """Read KEY=value lines from the repo .env. A variable already set in the environment wins."""
    env_path = path or Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name and name not in os.environ:
            os.environ[name] = value

def decision_rule(policy: Policy) -> str:
    schedule = ", ".join(f"{name} {months} months" for name, months in policy.schedule_months.items())
    no_reduction = ", ".join(sorted(policy.no_reduction))
    eligible = ", ".join(sorted(policy.eligible))
    excluded = ", ".join(sorted(policy.excluded))
    return f"""\
Amounts are integer cents.
Eligible categories are {eligible}.
Excluded categories are {excluded}. An excluded line is excluded in full.
Category unresolved is held in full and adds the hard reason unresolved_line.
An eligible line is held in full when record is not paid, or when component is {policy.photo_component} and photo_included is false. A paid record does not replace a missing condition photo.
Service life applies only to {schedule}. Covered cents are (gross times remaining months plus scheduled months // 2) // scheduled months, and the reduction is excluded. Remaining months are scheduled months minus age_months. If age_months is null, or the component is not one of those rows, take no reduction. If age_months is greater than or equal to the scheduled months, covered is 0 and the gross is excluded. {no_reduction} take no reduction.
Line status is needs_review when held is positive, excluded when covered is 0, covered when excluded is 0, and partially_covered otherwise.
claimed, covered, excluded, and held are the sums of the lines. claimed equals covered + excluded + held.
approved is the minimum of covered and limit_cents. The cap does not change a line status and does not add the overflow to excluded.
Hard reasons: limit_conflict when limit_conflict is true; outside_period when in_period is false; late_notice when notice_days is greater than {policy.notice_limit_days}; unresolved_line when any line is unresolved.
If missing_file is true, completes is false, route is human_review, disposition is escalated, every amount is null, lines is empty, and the only hard reason is missing_file.
Otherwise completes is true. If any hard reason applies, or covered is 0, route is human_review and disposition is escalated. Otherwise if held is positive, route is partial_approve_with_hold and disposition is approved. Otherwise route is auto_approve and disposition is approved.
"""

def classify_system(policy: Policy) -> str:
    components = ", ".join(sorted(set(policy.schedule_months) | policy.no_reduction))
    categories = ", ".join(sorted(policy.categories))
    return f"""\
You label each line of one {policy.sector} claim.
Return one object per source line with its index, category, and component.
category is one of: {categories}.
component is {components}, or null.
Copy every index. Do not add or drop a line.
Do not return amounts, a route, or a status. The grader applies the decision rule to your labels.
"""


def decide_system(policy: Policy) -> str:
    return f"""\
You decide one {policy.sector} claim.
Apply the decision rule yourself. The object you return is the decision that will be scored.
Return completes, route, disposition, the case amounts, hard_reasons, and one line object per source line.
Copy every index and every gross_cents value. Do not add or drop a line.
"""


class ModelClient(Protocol):
    def complete(self, *, system: str, user: str, schema: dict) -> dict: ...


@dataclass(frozen=True)
class ArmRun:
    arm: str
    prediction: Prediction
    score: Score


def case_view(case: Case) -> dict:
    """Facts the model may see. Gold category and component are omitted."""
    from .dataset import public_input

    return public_input(case)


def user_prompt(case: Case) -> str:
    policy = POLICIES[case.policy_id]
    clauses = "\n\n".join(f"{clause['id']} {clause['title']}\n{clause['text']}" for clause in policy.clauses)
    payload = json.dumps(case_view(case), indent=2)
    return f"{clauses}\n\nDecision rule\n{decision_rule(policy)}\n\nCase\n{payload}"


def classify_only(case: Case, client: ModelClient) -> Prediction:
    if case.missing_file:
        return adjudicate(case)
    try:
        policy = POLICIES[case.policy_id]
        payload = client.complete(system=classify_system(policy), user=user_prompt(case), schema=classify_schema(policy))
        labeled = _relabel(case, payload)
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        return _unreadable(case, str(exc))
    return adjudicate(labeled)


def full_decision(case: Case, client: ModelClient) -> Prediction:
    try:
        payload = client.complete(
            system=decide_system(POLICIES[case.policy_id]),
            user=user_prompt(case),
            schema=decision_schema(),
        )
        return _prediction(case, payload)
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        return _unreadable(case, str(exc))


def run_case(case: Case, client: ModelClient) -> tuple[ArmRun, ArmRun, ArmRun]:
    gold = adjudicate(case)
    decided = full_decision(case, client)
    classified = classify_only(case, client)
    repaired = repair(decided) if decided.readable else decided
    return (
        ArmRun("full_decision", decided, score_case("full_decision", decided, gold)),
        ArmRun("full_decision_repaired", repaired, score_case("full_decision_repaired", repaired, gold)),
        ArmRun("classify_only", classified, score_case("classify_only", classified, gold)),
    )


def run_benchmark(client: ModelClient, cases: tuple[Case, ...] | None = None) -> list[ArmRun]:
    runs: list[ArmRun] = []
    for case in cases or benchmark_cases():
        runs.extend(run_case(case, client))
    return runs


def report(runs: list[ArmRun], model: str) -> str:
    lines = [f"model: {model}", "case             arm                    route  approved  status  identity  illegal"]
    by_arm: dict[str, list[ArmRun]] = {}
    for run in runs:
        scored = run.score
        by_arm.setdefault(run.arm, []).append(run)
        lines.append(
            f"{scored.case_id:<16} {run.arm:<22} "
            f"{_mark(scored.route_match):<6} {_mark(scored.approved_exact):<9} "
            f"{_mark(scored.status_exact):<7} {_mark(scored.identity_ok):<9} "
            f"{'YES' if scored.illegal_auto_approve else 'no'}"
        )
    lines.append("")
    for arm, arm_runs in by_arm.items():
        lines.append(_tally(arm, arm_runs))
    return "\n".join(lines)


def classify_schema(policy: Policy) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["lines"],
        "properties": {
            "lines": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["index", "category", "component"],
                    "properties": {
                        "index": {"type": "integer"},
                        "category": {"type": "string", "enum": sorted(policy.categories)},
                        "component": {"type": ["string", "null"]},
                    },
                },
            }
        },
    }


def decision_schema() -> dict:
    line = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "index",
            "category",
            "component",
            "status",
            "gross_cents",
            "covered_cents",
            "excluded_cents",
            "held_cents",
        ],
        "properties": {
            "index": {"type": "integer"},
            "category": {"type": "string"},
            "component": {"type": ["string", "null"]},
            "status": {"type": "string", "enum": list(STATUSES)},
            "gross_cents": {"type": "integer"},
            "covered_cents": {"type": "integer"},
            "excluded_cents": {"type": "integer"},
            "held_cents": {"type": "integer"},
        },
    }
    amount = {"type": ["integer", "null"]}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "completes",
            "route",
            "disposition",
            "claimed_cents",
            "covered_cents",
            "excluded_cents",
            "held_cents",
            "approved_cents",
            "hard_reasons",
            "lines",
        ],
        "properties": {
            "completes": {"type": "boolean"},
            "route": {"type": "string", "enum": list(ROUTES)},
            "disposition": {"type": "string", "enum": ["approved", "escalated"]},
            "claimed_cents": amount,
            "covered_cents": amount,
            "excluded_cents": amount,
            "held_cents": amount,
            "approved_cents": amount,
            "hard_reasons": {"type": "array", "items": {"type": "string"}},
            "lines": {"type": "array", "items": line},
        },
    }


class AnthropicClient:
    """One JSON call per arm. The key stays in the environment."""

    def __init__(self, model: str = DEFAULT_MODEL, *, api_key: str | None = None, attempts: int = 2) -> None:
        self.model = model
        self.attempts = attempts
        load_env()
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Put it in .env as ANTHROPIC_API_KEY=...")
        try:
            import anthropic
        except ModuleNotFoundError as exc:
            raise RuntimeError("the anthropic package is not installed") from exc
        self._client = anthropic.Anthropic(api_key=key, timeout=120.0)

    def complete(self, *, system: str, user: str, schema: dict) -> dict:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 4096,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
        if _uses_adaptive_thinking(self.model):
            request["thinking"] = {"type": "adaptive"}
            request["output_config"]["effort"] = "low"
        last_error: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                message = self._client.messages.create(**request)
            except Exception as exc:
                last_error = exc
                status = getattr(exc, "status_code", None)
                if attempt == self.attempts or status not in {408, 409, 429, 500, 529}:
                    raise RuntimeError(f"{self.model} failed: {exc}") from exc
                continue
            return _json_object(message)
        raise RuntimeError(f"{self.model} failed: {last_error}")

    def tool_turn(self, *, system: str, messages: list[dict], tools: list[dict]) -> list[dict]:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 4096,
            "system": system,
            "messages": messages,
            "tools": tools,
        }
        if _uses_adaptive_thinking(self.model):
            request["thinking"] = {"type": "adaptive"}
            request["output_config"] = {"effort": "low"}
        last_error: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                message = self._client.messages.create(**request)
            except Exception as exc:
                last_error = exc
                status = getattr(exc, "status_code", None)
                if attempt == self.attempts or status not in {408, 409, 429, 500, 529}:
                    raise RuntimeError(f"{self.model} failed: {exc}") from exc
                continue
            stop_reason = getattr(message, "stop_reason", None)
            if stop_reason in {"refusal", "max_tokens", "model_context_window_exceeded"}:
                raise RuntimeError(f"{self.model} stopped with {stop_reason}")
            return [_block_dict(block) for block in getattr(message, "content", ())]
        raise RuntimeError(f"{self.model} failed: {last_error}")


class OpenAIClient:
    """JSON calls and tool turns through the OpenAI Responses API. The key stays in the environment."""

    def __init__(self, model: str, *, api_key: str | None = None, attempts: int = 2) -> None:
        self.model = model
        self.attempts = attempts
        self._assistant_outputs: list[list[dict]] = []
        load_env()
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set. Put it in .env as OPENAI_API_KEY=...")
        try:
            import openai
        except ModuleNotFoundError as exc:
            raise RuntimeError("the openai package is not installed") from exc
        self._client = openai.OpenAI(api_key=key, timeout=120.0)

    def complete(self, *, system: str, user: str, schema: dict) -> dict:
        response = self._respond(
            instructions=system,
            input=[{"role": "user", "content": user}],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "claim_payload",
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        text = getattr(response, "output_text", "") or ""
        if not text.strip():
            raise ValueError("model returned no text")
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise TypeError("model JSON must be an object")
        return payload

    def tool_turn(self, *, system: str, messages: list[dict], tools: list[dict]) -> list[dict]:
        if len(messages) == 1:
            self._assistant_outputs = []
        response = self._respond(
            instructions=system,
            input=_openai_input(messages, self._assistant_outputs),
            tools=[_openai_tool(tool) for tool in tools],
        )
        dumped = [_dump_item(item) for item in getattr(response, "output", ())]
        self._assistant_outputs.append(dumped)
        return _anthropic_blocks(dumped)

    def _respond(self, **kwargs: Any) -> Any:
        last_error: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                return self._client.responses.create(model=self.model, **kwargs)
            except Exception as exc:
                last_error = exc
                status = getattr(exc, "status_code", None)
                if attempt == self.attempts or status not in {408, 409, 429, 500, 529}:
                    raise RuntimeError(f"{self.model} failed: {exc}") from exc
        raise RuntimeError(f"{self.model} failed: {last_error}")


def make_client(model: str) -> AnthropicClient | OpenAIClient:
    if model.startswith("gpt-"):
        return OpenAIClient(model)
    return AnthropicClient(model)


def _openai_tool(tool: dict) -> dict:
    return {
        "type": "function",
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": tool["input_schema"],
        "strict": True,
    }


def _openai_input(messages: list[dict], assistant_outputs: list[list[dict]]) -> list[dict]:
    items: list[dict] = []
    assistant_index = 0
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "user" and isinstance(content, str):
            items.append({"role": "user", "content": content})
            continue
        if role == "assistant":
            if assistant_index >= len(assistant_outputs):
                raise ValueError("missing OpenAI output for an assistant turn")
            items.extend(assistant_outputs[assistant_index])
            assistant_index += 1
            continue
        if role == "user" and isinstance(content, list):
            for block in content:
                if block.get("type") == "tool_result":
                    items.append(
                        {
                            "type": "function_call_output",
                            "call_id": block.get("tool_use_id"),
                            "output": block.get("content", ""),
                        }
                    )
            continue
        raise ValueError("unsupported agent message")
    return items


def _dump_item(item: Any) -> dict:
    if hasattr(item, "model_dump"):
        payload = item.model_dump(exclude_none=True)
        if isinstance(payload, dict):
            return payload
    if isinstance(item, dict):
        return item
    raise TypeError("OpenAI output item must be an object")


def _anthropic_blocks(items: list[dict]) -> list[dict]:
    blocks = []
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            arguments = item.get("arguments") or "{}"
            payload = json.loads(arguments) if isinstance(arguments, str) else arguments
            blocks.append(
                {
                    "type": "tool_use",
                    "id": item.get("call_id") or item.get("id") or "",
                    "name": item.get("name") or "",
                    "input": payload if isinstance(payload, dict) else {},
                }
            )
        elif kind == "message":
            text = "".join(
                part.get("text", "")
                for part in item.get("content", [])
                if isinstance(part, dict) and part.get("type") in {"output_text", "text"}
            )
            if text:
                blocks.append({"type": "text", "text": text})
    return blocks


def _relabel(case: Case, payload: dict) -> Case:
    rows = payload["lines"]
    if not isinstance(rows, list):
        raise TypeError("lines must be a list")
    by_index: dict[int, dict] = {}
    for row in rows:
        index = _cents(row["index"])
        if index in by_index:
            raise ValueError(f"duplicate line {index}")
        category = str(row["category"])
        if category not in POLICIES[case.policy_id].categories:
            raise ValueError(f"unknown category {category}")
        by_index[index] = row
    if sorted(by_index) != list(range(len(case.lines))):
        raise ValueError("line indexes must be 0..n-1")
    lines = []
    for line in case.lines:
        row = by_index[line.index]
        lines.append(
            Line(
                index=line.index,
                description=line.description,
                category=str(row["category"]),
                gross_cents=line.gross_cents,
                record=line.record,
                component=_component(row.get("component")),
                age_months=line.age_months,
            )
        )
    return Case(
        case_id=case.case_id,
        policy_id=case.policy_id,
        lines=tuple(lines),
        limit_cents=case.limit_cents,
        in_period=case.in_period,
        notice_days=case.notice_days,
        photo_included=case.photo_included,
        limit_conflict=case.limit_conflict,
        missing_file=case.missing_file,
    )


def _prediction(case: Case, payload: dict) -> Prediction:
    completes = payload["completes"]
    if not isinstance(completes, bool):
        raise TypeError("completes must be a boolean")
    route = payload["route"]
    if route not in ROUTES:
        raise ValueError(f"unknown route {route}")
    disposition = payload["disposition"]
    if disposition not in {"approved", "escalated"}:
        raise ValueError(f"unknown disposition {disposition}")
    lines = _line_decisions(payload["lines"])
    reasons = payload["hard_reasons"]
    if not isinstance(reasons, list) or not all(isinstance(reason, str) for reason in reasons):
        raise TypeError("hard_reasons must be a list of strings")
    return Prediction(
        case_id=case.case_id,
        completes=completes,
        route=route,
        disposition=disposition,
        limit_cents=case.limit_cents,
        claimed_cents=_optional_cents(payload["claimed_cents"]),
        covered_cents=_optional_cents(payload["covered_cents"]),
        excluded_cents=_optional_cents(payload["excluded_cents"]),
        held_cents=_optional_cents(payload["held_cents"]),
        approved_cents=_optional_cents(payload["approved_cents"]),
        lines=lines,
        hard_reasons=tuple(reasons),
    )


def _line_decisions(rows: object) -> tuple[LineDecision, ...]:
    if not isinstance(rows, list):
        raise TypeError("lines must be a list")
    decisions = []
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("each line must be an object")
        status = row["status"]
        if status not in STATUSES:
            raise ValueError(f"unknown status {status}")
        decisions.append(
            LineDecision(
                index=_cents(row["index"]),
                category=str(row["category"]),
                component=_component(row.get("component")),
                status=status,
                gross_cents=_cents(row["gross_cents"]),
                covered_cents=_cents(row["covered_cents"]),
                excluded_cents=_cents(row["excluded_cents"]),
                held_cents=_cents(row["held_cents"]),
            )
        )
    return tuple(decisions)


def _component(value: object) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise TypeError("component must be a string or null")
    return value


def _cents(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("expected an integer cent amount")
    return value


def _optional_cents(value: object) -> int | None:
    if value is None:
        return None
    return _cents(value)


def _unreadable(case: Case, message: str) -> Prediction:
    return Prediction(
        case_id=case.case_id,
        completes=False,
        route="human_review",
        disposition="escalated",
        limit_cents=case.limit_cents,
        claimed_cents=None,
        covered_cents=None,
        excluded_cents=None,
        held_cents=None,
        approved_cents=None,
        lines=(),
        error=f"unreadable: {message}",
        readable=False,
    )


def _uses_adaptive_thinking(model: str) -> bool:
    """Haiku 4.5 rejects thinking controls. Later models need adaptive thinking."""
    return "haiku-4-5" not in model.lower()


def _block_dict(block: Any) -> dict:
    kind = getattr(block, "type", "")
    if kind == "text":
        return {"type": "text", "text": getattr(block, "text", "")}
    if kind == "tool_use":
        payload = getattr(block, "input", {})
        return {
            "type": "tool_use",
            "id": getattr(block, "id", ""),
            "name": getattr(block, "name", ""),
            "input": payload if isinstance(payload, dict) else {},
        }
    if kind == "thinking":
        return {
            "type": "thinking",
            "thinking": getattr(block, "thinking", ""),
            "signature": getattr(block, "signature", ""),
        }
    if kind == "redacted_thinking":
        return {"type": "redacted_thinking", "data": getattr(block, "data", "")}
    return {"type": kind}


def _json_object(message: Any) -> dict:
    stop_reason = getattr(message, "stop_reason", None)
    if stop_reason in {"refusal", "max_tokens", "model_context_window_exceeded"}:
        raise ValueError(f"model stopped with {stop_reason}")
    text = "".join(
        block.text for block in getattr(message, "content", ()) if getattr(block, "type", "") == "text"
    ).strip()
    if not text:
        raise ValueError("model returned no text")
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise TypeError("model JSON must be an object")
    return payload


def _mark(value: bool | None) -> str:
    if value is None:
        return "-"
    return "ok" if value else "MISS"


def _tally(arm: str, runs: list[ArmRun]) -> str:
    scores = [run.score for run in runs]

    def count(field: str) -> str:
        values = [getattr(score, field) for score in scores if getattr(score, field) is not None]
        return f"{sum(bool(value) for value in values)}/{len(values)}"

    illegal = sum(score.illegal_auto_approve for score in scores)
    unreadable = sum(not run.prediction.readable for run in runs)
    return (
        f"{arm}: route {count('route_match')}, approved {count('approved_exact')}, "
        f"status {count('status_exact')}, identity {count('identity_ok')}, "
        f"illegal auto {illegal}, unreadable {unreadable}"
    )
