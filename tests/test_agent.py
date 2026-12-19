from claim_boundary.agent import run_agent
from claim_boundary.cases import dev_cases
from claim_boundary.gold import adjudicate


def _case(case_id: str):
    return next(case for case, _mechanism in dev_cases() if case.case_id == case_id)


class ScriptedAgent:
    def __init__(self, turns: list[list[dict]]) -> None:
        self.turns = list(turns)
        self.seen_users: list[str] = []

    def tool_turn(self, *, system: str, messages: list[dict], tools: list[dict]) -> list[dict]:
        self.seen_users.append(str(messages[0]["content"]))
        return self.turns.pop(0)


def test_agent_prompt_hides_gold_labels():
    case = _case("mc-frame-labor")
    gold = adjudicate(case)
    client = ScriptedAgent(
        [
            [
                {
                    "type": "tool_use",
                    "id": "1",
                    "name": "apply_fold",
                    "input": {"lines": [{"index": 0, "category": "labor", "component": "frame_labor"}]},
                }
            ],
            [
                {
                    "type": "tool_use",
                    "id": "2",
                    "name": "submit_decision",
                    "input": _decision_input(gold),
                }
            ],
        ]
    )
    run = run_agent(case, client)
    assert '"category"' not in client.seen_users[0]
    assert '"component"' not in client.seen_users[0]
    assert run.called_fold is True
    assert run.score.route_match is True
    assert run.score.approved_exact is True
    assert run.prediction.approved_cents == 12000


def test_fold_keeps_the_dwelling_policy():
    case = _case("dw-happy")
    client = ScriptedAgent(
        [
            [
                {
                    "type": "tool_use",
                    "id": "1",
                    "name": "apply_fold",
                    "input": {
                        "lines": [
                            {"index": 0, "category": "structure", "component": "window_sash"},
                            {"index": 1, "category": "labor", "component": "roof_labor"},
                        ]
                    },
                }
            ],
            [
                {
                    "type": "tool_use",
                    "id": "2",
                    "name": "submit_decision",
                    "input": _decision_input(adjudicate(case)),
                }
            ],
        ]
    )
    run = run_agent(case, client)
    assert run.prediction.readable is True
    assert run.score.approved_exact is True
    assert run.prediction.approved_cents == 12000


def test_agent_missing_file_does_not_call_the_model():
    case = _case("mc-missing")
    client = ScriptedAgent([])
    run = run_agent(case, client)
    assert client.seen_users == []
    assert run.called_fold is False
    assert run.prediction.approved_cents is None
    assert run.score.route_match is True


def _decision_input(gold) -> dict:
    payload = gold.as_dict()
    payload.pop("readable", None)
    payload.pop("error", None)
    payload.pop("case_id", None)
    payload.pop("limit_cents", None)
    payload["lines"] = list(payload["lines"])
    payload["hard_reasons"] = list(payload["hard_reasons"])
    return payload
