import importlib.util
import json
import sys
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from test_ehr_web_browser import _require_browser

from charcot_gym import load_tasks
from charcot_gym.ehr_web.oracle import oracle_plan
from charcot_gym.runner.client import ChatCompletionError

spec = importlib.util.spec_from_file_location(
    "gym_openrouter_pilot",
    Path(__file__).resolve().parents[1] / "scripts" / "openrouter_pilot.py",
)
assert spec is not None and spec.loader is not None
pilot = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pilot
spec.loader.exec_module(pilot)
Budget, PilotClient, Route = pilot.Budget, pilot.PilotClient, pilot.Route


def test_provider_calls_reserve_and_reconcile_before_allowing_another_call():
    route = Route("fixture/model", "fixture", 100_000, Decimal("0.0000002"), Decimal("0.0000002"))
    budget = Budget()
    budget.spent[route.model] = Decimal("9.94")

    def respond(request):
        payload = json.loads(request.content)
        assert payload["usage"] == {"include": True}
        assert payload["provider"]["only"] == ["fixture"]
        assert payload["provider"]["max_price"] == {
            "prompt": 0.2,
            "completion": 0.2,
            "request": 0,
            "image": 0,
        }
        assert budget.reserved == route.ceiling
        return httpx.Response(200, json={"usage": {"cost": 0.025}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = PilotClient(http, route, budget, 1)
        assert not budget.can_launch()
        client.complete([], [])
        assert budget.spent[route.model] == Decimal("9.965")
        assert budget.reserved == 0
        with pytest.raises(ChatCompletionError, match="cost ceiling"):
            client.complete([], [])


def test_unknown_provider_cost_halts_without_releasing_the_reservation():
    route = Route("fixture/model", "fixture", 100_000, Decimal("0.0000002"), Decimal("0.0000002"))
    budget = Budget()
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={}))
    with httpx.Client(transport=transport) as http:
        client = PilotClient(http, route, budget, 1)
        with pytest.raises(ChatCompletionError, match="could not be reconciled"):
            client.complete([], [])
        assert budget.reserved == route.ceiling
        assert not budget.can_launch()
        with pytest.raises(ChatCompletionError, match="cost ceiling"):
            client.complete([], [])


def test_resume_preserves_spend_and_does_not_replay_completed_episodes(tmp_path):
    task = next(task for task in load_tasks() if task.family == "claims")
    (tmp_path / "spend.json").write_text(
        json.dumps(
            {
                "by_model_usd": {"fixture/model": "8"},
                "unreconciled_reservations_usd": "1",
                "halted": False,
            }
        )
    )
    (tmp_path / "episodes.jsonl").write_text(
        "\n".join(
            json.dumps({"task_id": task.id, "attempt": n, "error": error})
            for n, error in [(1, None), (2, "OpenRouter HTTP 429")]
        )
    )

    budget = pilot._start_budget(tmp_path, resume=True)
    assert budget.spent["fixture/model"] == 8
    assert budget.reserved == 1
    assert not budget.can_launch()
    assert [attempt for _, attempt in pilot._jobs(tmp_path, [task])] == [3, 4, 5]
    with pytest.raises(ValueError, match="only once"):
        pilot._start_budget(tmp_path, resume=True)


def test_browser_pilot_client_reaches_the_real_terminal_verifier():
    _require_browser()
    task = next(task for task in load_tasks() if task.modality == "browser")

    class ScriptedClient:
        def __init__(self):
            self.actions = iter(oracle_plan(task))

        def complete(self, messages, tools, *, timeout_s=None):
            assert "[nav-" in str(messages[-1]["content"])
            action = next(self.actions).model_dump(exclude_none=True)
            tool = action.pop("type")
            assert tool in {schema["function"]["name"] for schema in tools}
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": str(len(messages)),
                                    "function": {"name": tool, "arguments": json.dumps(action)},
                                }
                            ]
                        }
                    }
                ],
                "usage": {"cost": 0.0001},
            }

    result = pilot.run_browser_episode(task, ScriptedClient(), attempt=1, timeout=30)
    assert result.score is not None and result.score.passed
    assert result.cost_usd > 0
