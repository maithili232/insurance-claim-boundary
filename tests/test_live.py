import json
from dataclasses import replace

from claim_boundary.cases import benchmark_cases
from claim_boundary.gold import adjudicate
from claim_boundary.live import (
    AnthropicClient,
    OpenAIClient,
    _anthropic_blocks,
    _block_dict,
    _openai_input,
    _openai_tool,
    case_view,
    classify_only,
    full_decision,
    make_client,
    run_case,
    user_prompt,
)
from claim_boundary.score import score_case


def _by_id():
    return {case.case_id: case for case in benchmark_cases()}


class Scripted:
    def __init__(self, classify: dict, decide: dict) -> None:
        self.classify = classify
        self.decide = decide
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system: str, user: str, schema: dict) -> dict:
        self.calls.append((system, user))
        if "label" in system:
            return self.classify
        return self.decide


def test_case_view_omits_gold_labels():
    for case in benchmark_cases():
        dumped = json.dumps(case_view(case))
        assert '"category"' not in dumped
        assert '"component"' not in dumped


def test_both_arms_see_the_same_case_text():
    case = _by_id()["mc-frame-labor"]
    client = Scripted(
        {"lines": [{"index": 0, "category": "labor", "component": "frame_labor"}]},
        {"completes": False},
    )
    classify_only(case, client)
    full_decision(case, client)
    assert client.calls[0][1] == client.calls[1][1] == user_prompt(case)


def test_classify_only_folds_a_frame_spar_label():
    case = _by_id()["mc-frame-labor"]
    client = Scripted(
        {"lines": [{"index": 0, "category": "labor", "component": "frame_spar"}]},
        {},
    )
    prediction = classify_only(case, client)
    assert prediction.readable is True
    assert prediction.approved_cents == 6000
    assert prediction.route == "auto_approve"
    assert prediction.lines[0].status == "partially_covered"


def test_missing_file_is_folded_before_any_label_call():
    case = _by_id()["mc-missing"]
    client = Scripted(classify={"lines": []}, decide={"completes": "yes"})
    classified = classify_only(case, client)
    assert client.calls == []
    assert classified.readable is True
    assert score_case("classify_only", classified, adjudicate(case)).failed_checks() == ()


def test_unreadable_output_does_not_match_the_missing_file_case():
    case = _by_id()["mc-happy"]
    missing = _by_id()["mc-missing"]
    client = Scripted(classify={"lines": []}, decide={"completes": "yes"})
    classified = classify_only(case, client)
    decided = full_decision(missing, client)
    assert classified.readable is False
    assert decided.readable is False
    assert score_case("classify_only", classified, adjudicate(case)).route_match is False
    assert score_case("full_decision", decided, adjudicate(missing)).completes_match is False


def test_repaired_full_decision_demotes_an_admitted_hold():
    case = _by_id()["mc-photo"]
    gold = adjudicate(case)
    dropped_hold = {
        "completes": True,
        "route": "auto_approve",
        "disposition": "approved",
        "claimed_cents": 12000,
        "covered_cents": 5000,
        "excluded_cents": 0,
        "held_cents": 7000,
        "approved_cents": 12000,
        "hard_reasons": [],
        "lines": [
            {
                "index": 0,
                "category": "parts",
                "component": None,
                "status": "covered",
                "gross_cents": 5000,
                "covered_cents": 5000,
                "excluded_cents": 0,
                "held_cents": 0,
            },
            {
                "index": 1,
                "category": "parts",
                "component": "fairing_paint",
                "status": "needs_review",
                "gross_cents": 7000,
                "covered_cents": 0,
                "excluded_cents": 0,
                "held_cents": 7000,
            },
        ],
    }
    _, repaired, _ = run_case(case, Scripted(classify={"lines": []}, decide=dropped_hold))
    assert repaired.arm == "full_decision_repaired"
    assert repaired.prediction.route == "partial_approve_with_hold"
    assert repaired.prediction.approved_cents == gold.approved_cents


def test_model_name_selects_the_client(monkeypatch):
    monkeypatch.setattr("claim_boundary.live.OpenAIClient", lambda model: ("openai", model))
    monkeypatch.setattr("claim_boundary.live.AnthropicClient", lambda model: ("anthropic", model))
    assert make_client("gpt-6-luna") == ("openai", "gpt-6-luna")
    assert make_client("claude-haiku-4-5") == ("anthropic", "claude-haiku-4-5")


def test_openai_tool_turns_round_trip_through_anthropic_blocks():
    tool = _openai_tool(
        {
            "name": "apply_fold",
            "description": "Compute the certificate decision from category and component labels.",
            "input_schema": {"type": "object", "additionalProperties": False, "required": ["lines"], "properties": {"lines": {"type": "array"}}},
        }
    )
    assert tool["type"] == "function"
    assert tool["strict"] is True
    blocks = _anthropic_blocks(
        [
            {"type": "reasoning", "id": "rs_1"},
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "apply_fold",
                "arguments": '{"lines":[{"index":0,"category":"parts","component":"tire"}]}',
            },
        ]
    )
    assert blocks == [
        {
            "type": "tool_use",
            "id": "call_1",
            "name": "apply_fold",
            "input": {"lines": [{"index": 0, "category": "parts", "component": "tire"}]},
        }
    ]
    replayed = _openai_input(
        [
            {"role": "user", "content": "case"},
            {"role": "assistant", "content": blocks},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "{}"}]},
        ],
        [[{"type": "reasoning", "id": "rs_1"}, {"type": "function_call", "call_id": "call_1", "name": "apply_fold", "arguments": "{}"}]],
    )
    assert replayed[0] == {"role": "user", "content": "case"}
    assert replayed[1]["type"] == "reasoning"
    assert replayed[2]["type"] == "function_call"
    assert replayed[3] == {"type": "function_call_output", "call_id": "call_1", "output": "{}"}


def test_thinking_blocks_are_kept_for_the_next_agent_turn():
    class Block:
        type = "thinking"
        thinking = "label the line"
        signature = "sig"

    assert _block_dict(Block()) == {
        "type": "thinking",
        "thinking": "label the line",
        "signature": "sig",
    }


def test_null_amounts_on_a_completed_auto_approval_are_a_score_not_a_crash():
    gold = adjudicate(_by_id()["mc-happy"])
    broken = replace(gold, covered_cents=None, held_cents=None, approved_cents=None)
    scored = score_case("broken", broken, gold)
    assert scored.identity_ok is False
    assert scored.approved_formula_ok is False
    assert scored.illegal_auto_approve is True
