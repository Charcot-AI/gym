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
        assert budget.reserved == route.ceiling(2048)
        return httpx.Response(200, json={"usage": {"cost": 0.025}, "choices": [{}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = PilotClient(http, [route], budget, 10)
        assert not budget.can_launch()
        client.complete([], [])
        assert budget.spent[route.model] == Decimal("9.965")
        assert budget.reserved == 0
        with pytest.raises(ChatCompletionError, match="cost ceiling"):
            client.complete([], [])


def test_provider_failure_keeps_reservation_and_retries_on_bounded_fallback():
    route = Route("fixture/model", "fixture", 100_000, Decimal("0.0000002"), Decimal("0.0000002"))
    budget = Budget()
    fallback = Route(route.model, "fallback", route.context, route.prompt, route.completion)

    def respond(request):
        payload = json.loads(request.content)
        if payload["provider"]["only"] == ["fixture"]:
            return httpx.Response(521, json={})
        assert payload["provider"]["only"] == ["fallback"]
        assert budget.reserved == route.ceiling(2048) + fallback.ceiling(2048)
        return httpx.Response(200, json={"usage": {"cost": 0.025}, "choices": [{}]})

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as http:
        client = PilotClient(http, [route, fallback], budget, 10)
        client.complete([], [])
        assert budget.reserved == route.ceiling(2048)
        assert budget.spent[route.model] == Decimal("0.025")
        assert budget.can_launch()


def test_resume_preserves_spend_and_does_not_replay_completed_episodes(tmp_path):
    task = next(task for task in load_tasks() if task.family == "claims")
    (tmp_path / "spend.json").write_text(
        json.dumps(
            {
                "by_model_usd": {"fixture/model": "8"},
                "unreconciled_reservations_usd": "1.5",
                "halted": True,
            }
        )
    )
    (tmp_path / "episodes.jsonl").write_text(
        "\n".join(
            json.dumps({"task_id": task.id, "attempt": n, "score": score})
            for n, score in [(1, 0), (2, None)]
        )
    )

    budget = pilot._start_budget(tmp_path, resume=True)
    assert budget.spent["fixture/model"] == 8
    assert budget.reserved == Decimal("1.5")
    assert not budget.can_launch()
    assert [attempt for _, attempt in pilot._jobs(tmp_path, [task])] == [3, 4, 5, 6]
    assert pilot._start_budget(tmp_path, resume=True).reserved == budget.reserved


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


def test_scheduler_stops_retrying_episodes_that_never_dispatch(tmp_path, monkeypatch):
    task = next(task for task in load_tasks() if task.family == "claims")
    attempts = []

    def expire(task, attempt, client, timeout):
        attempts.append(attempt)
        if len(attempts) > 2 * pilot.ATTEMPTS:
            pytest.fail("scheduler kept retrying an episode without spending")
        return (
            type(
                "Result",
                (),
                dict(
                    task=task, attempt=attempt, status="errored", score=None, error_kind="timeout"
                ),
            )(),
            [],
            [],
        )

    monkeypatch.setattr(pilot, "_episode", expire)
    monkeypatch.setattr(pilot, "_write_result", lambda *_: None)
    pilot._run_jobs([task], {"model": None}, tmp_path, Budget(), 10)
    assert sorted(attempts) == list(range(1, 2 * pilot.ATTEMPTS + 1))


def test_resume_at_launch_cutoff_does_not_probe(tmp_path, monkeypatch):
    budget = Budget()
    budget.spent["model"] = pilot.EPISODE_CUTOFF
    monkeypatch.setattr(pilot, "_start_budget", lambda *args, **kwargs: budget)
    monkeypatch.setattr(
        pilot.httpx, "Client", lambda **kwargs: pytest.fail("opened provider client")
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    pilot._run_pilot(tmp_path, 10, resume=True, models=tuple(pilot.MODELS))


def test_resume_below_cutoff_skips_probe_that_could_use_remaining_headroom(tmp_path, monkeypatch):
    budget = Budget()
    budget.spent["model"] = pilot.EPISODE_CUTOFF - Decimal("0.01")
    route = Route("model", "fixture", 100_000, Decimal("0.000001"), Decimal("0.000001"))
    monkeypatch.setattr(pilot, "_start_budget", lambda *args, **kwargs: budget)
    monkeypatch.setattr(pilot, "lookup_routes", lambda *args, **kwargs: [[route]])
    monkeypatch.setattr(
        pilot,
        "confirm_image_tools",
        lambda _: pytest.fail("probe could use all remaining headroom"),
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    pilot._run_pilot(tmp_path, 10, resume=True, models=(route.model,))


def test_budget_limit_scales_the_launch_cutoff_and_reservation_cap():
    budget = Budget(limit=Decimal(20))
    budget.spent["model"] = Decimal(19) - Decimal("0.01")
    assert budget.can_launch()
    budget.spent["model"] = Decimal(19)
    assert not budget.can_launch()
    budget.spent["model"] = Decimal(15)
    budget.reserve(Decimal(5))
    with pytest.raises(ChatCompletionError, match="ceiling"):
        budget.reserve(Decimal("0.01"))


def test_resume_keeps_the_recorded_spend_cap_unless_overridden(tmp_path):
    pilot._start_budget(tmp_path, resume=False, limit=Decimal(20))
    assert pilot._start_budget(tmp_path, resume=True).limit == Decimal(20)
    assert pilot._start_budget(tmp_path, resume=True, limit=Decimal(15)).limit == Decimal(15)
    assert json.loads((tmp_path / "spend.json").read_text())["limit_usd"] == "15"


@pytest.mark.parametrize("value", ["9,50", "0", "-1", "nan", "inf"])
def test_cli_rejects_malformed_spend_caps(value, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(sys, "argv", ["pilot", "--out", str(tmp_path), "--limit", value])
    monkeypatch.setattr(pilot, "run_pilot", lambda *a, **kw: pytest.fail("accepted bad cap"))
    with pytest.raises(SystemExit) as exc:
        pilot.main()
    assert exc.value.code == 2
    assert "positive amount in USD" in capsys.readouterr().err


def test_cli_rejects_timeouts_below_the_retry_margin(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(sys, "argv", ["pilot", "--out", str(tmp_path), "--timeout", "4"])
    monkeypatch.setattr(
        pilot, "run_pilot", lambda *a, **kw: pytest.fail("accepted unusable deadline")
    )
    with pytest.raises(SystemExit) as exc:
        pilot.main()
    assert exc.value.code == 2
    assert "at least 5 seconds" in capsys.readouterr().err


def test_browser_episode_does_not_score_after_deadline(monkeypatch):
    _require_browser()
    task = next(task for task in load_tasks() if task.modality == "browser")
    browser = sys.modules[pilot.run_browser_episode.__module__]
    now = [0.0]
    monkeypatch.setattr(
        browser, "time", type("Clock", (), {"monotonic": staticmethod(lambda: now[0])})
    )

    class LateSubmit:
        def complete(self, messages, tools, *, timeout_s):
            now[0] = 11.0
            return {"usage": {"cost": 0}, "choices": [{"message": {"content": "{}"}}]}

    result = pilot.run_browser_episode(task, LateSubmit(), attempt=1, timeout=10)
    assert result.score is None
    assert result.error_kind == "episode_deadline"


@pytest.mark.parametrize(("tier", "max_output"), [("standard", 2048), ("hard", 16384)])
def test_pilot_uses_cli_generation_settings_and_tier_reservation(tier, max_output):
    task = next(t for t in load_tasks() if t.difficulty == tier)
    route = Route("fixture/model", "fixture", 100_000, Decimal("0.000001"), Decimal("0.00001"))
    budget = Budget()

    def respond(request):
        payload = json.loads(request.content)
        assert payload["temperature"] == 0
        assert payload["max_tokens"] == max_output
        assert request.extensions["timeout"]["read"] == 60
        assert budget.reserved == 2 * (100_000 * route.prompt + max_output * route.completion)
        return httpx.Response(200, json={"usage": {"cost": 0.025}, "choices": [{}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = PilotClient(http, [route], budget, pilot.EPISODE_TIMEOUT)
        client.for_task(task).complete([], [])
    assert budget.reserved == 0


@pytest.mark.parametrize("color", ["red", "blue"])
def test_image_tool_probe_validates_image_and_tool_reply_offline(color):
    route = Route("fixture/model", "fixture", 100_000, Decimal("0.0000002"), Decimal("0.0000002"))

    def respond(request):
        payload = json.loads(request.content)
        assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith(
            "data:image/png;"
        )
        assert payload["tool_choice"]["function"]["name"] == "image_observed"
        return httpx.Response(
            200,
            json={
                "usage": {"cost": 0},
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "image_observed",
                                        "arguments": json.dumps({"color": color}),
                                    },
                                }
                            ]
                        }
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = PilotClient(http, [route], Budget(), pilot.EPISODE_TIMEOUT)
        if color == "red":
            pilot.confirm_image_tools(client)
        else:
            with pytest.raises(ValueError, match="image and tool probe failed"):
                pilot.confirm_image_tools(client)


def test_pilot_persists_metadata_for_each_dispatched_call(tmp_path, monkeypatch):
    task = next(t for t in load_tasks() if t.family == "claims" and t.modality == "text")
    route = Route("fixture/model", "fixture", 10_000, Decimal("0.000001"), Decimal("0.000001"))
    responses = iter(
        [
            httpx.Response(429, json={"error": {"message": "fixture"}}),
            httpx.Response(
                200,
                json={
                    "usage": {"cost": 0, "prompt_tokens": 17, "completion_tokens": 9},
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {
                                "tool_calls": [
                                    {"id": "1", "function": {"name": "submit", "arguments": "{"}},
                                ]
                            },
                        }
                    ],
                },
            ),
        ]
    )
    monkeypatch.setattr(pilot.time, "sleep", lambda _: None)
    with httpx.Client(transport=httpx.MockTransport(lambda _: next(responses))) as http:
        client = PilotClient(http, [route], Budget(), pilot.EPISODE_TIMEOUT)
        episode, calls, _ = pilot._episode(task, 1, client, pilot.EPISODE_TIMEOUT)
    (tmp_path / "failures").mkdir()
    pilot._write_result(tmp_path, episode, calls)
    assert json.loads((tmp_path / "episodes.jsonl").read_text())["calls"] == [
        {
            "prompt_tokens": None,
            "completion_tokens": None,
            "finish_reason": None,
            "malformed_tool_calls": None,
        },
        {
            "prompt_tokens": 17,
            "completion_tokens": 9,
            "finish_reason": "length",
            "malformed_tool_calls": 1,
        },
    ]


def test_deeply_nested_tool_arguments_do_not_hold_a_billed_reservation():
    route = Route("fixture/model", "fixture", 10_000, Decimal("0.000001"), Decimal("0.000001"))
    budget = Budget()
    depth = 10_000
    reply = {
        "usage": {"cost": 0.01},
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "1",
                            "function": {"name": "submit", "arguments": "[" * depth + "]" * depth},
                        },
                    ]
                }
            }
        ],
    }
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    with httpx.Client(transport=transport) as http:
        client = PilotClient(http, [route], budget, pilot.EPISODE_TIMEOUT)
        client.complete([], [])
    assert client.calls[0]["malformed_tool_calls"] == 1
    assert budget.reserved == 0
    assert budget.spent[route.model] == Decimal("0.01")


def test_resume_reuses_recorded_model_pair_and_rejects_mismatches(tmp_path, monkeypatch):
    models = ("qwen/qwen3-vl-30b-a3b-instruct", "mistralai/mistral-small-3.2-24b-instruct")
    (tmp_path / "spend.json").write_text(json.dumps({"by_model_usd": {m: "0" for m in models}}))
    dispatched = []
    monkeypatch.setattr(pilot, "_run_pilot", lambda *a, **kw: dispatched.append(kw["models"]))
    pilot.run_pilot(tmp_path, 60, resume=True, models=None)
    assert dispatched == [models]
    with pytest.raises(ValueError, match="recorded model pair"):
        pilot.run_pilot(tmp_path, 60, resume=True, models=tuple(pilot.MODELS))
    assert dispatched == [models]


def test_fresh_checkpoint_records_pair_even_before_any_paid_calls(tmp_path):
    models = tuple(reversed(pilot.MODELS))
    pilot._start_budget(tmp_path, resume=False, models=models)
    assert pilot._resume_models(tmp_path) == models


def test_resume_accepts_explicit_pair_for_partial_legacy_checkpoint(tmp_path, monkeypatch):
    models = ("qwen/qwen3-vl-30b-a3b-instruct", "mistralai/mistral-small-3.2-24b-instruct")
    (tmp_path / "spend.json").write_text(
        json.dumps({"by_model_usd": {models[0]: "0.10"}, "unreconciled_reservations_usd": "0.02"})
    )
    with pytest.raises(ValueError, match="recorded model pair"):
        pilot.run_pilot(tmp_path, 60, resume=True, models=None)
    with pytest.raises(ValueError, match="recorded legacy model"):
        pilot.run_pilot(tmp_path, 60, resume=True, models=tuple(pilot.MODELS))

    budgets = []
    monkeypatch.setattr(
        pilot,
        "_run_pilot",
        lambda output, timeout, *, resume, models, limit: budgets.append(
            pilot._start_budget(output, resume=resume, models=models, limit=limit)
        ),
    )
    pilot.run_pilot(tmp_path, 60, resume=True, models=models)
    assert pilot._resume_models(tmp_path) == models
    assert budgets[0].spent == {models[0]: Decimal("0.10")}
    assert budgets[0].reserved == Decimal("0.02")


def test_provider_http_errors_keep_a_truncated_redacted_body(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot.time, "sleep", lambda _: None)
    route = Route("fixture/model", "fixture", 10_000, Decimal("0.000001"), Decimal("0.000001"))
    budget = Budget(output=tmp_path)
    message = (
        "bad request sk-or-v1-fixturesecret Bearer fixture-token fixture-key-value " + "x" * 3000
    )
    error = {"error": {"message": message, "metadata": {"provider_name": "Upstream"}}}
    with httpx.Client(
        headers={"Authorization": "Bearer fixture-key-value"},
        transport=httpx.MockTransport(lambda _: httpx.Response(400, json=error)),
    ) as http:
        client = PilotClient(http, [route], budget, 10)
        with pytest.raises(ChatCompletionError, match="HTTP 400"):
            client.complete([], [])
    detail = client.errors[-1]
    assert len(client.errors) == 2
    assert detail["status"] == 400
    assert detail["provider"] == "Upstream"
    assert len(detail["body"]) == pilot.ERROR_BODY_LIMIT
    assert "bad request [redacted] [redacted] [redacted]" in detail["body"]
    assert "fixturesecret" not in detail["body"]
    assert "fixture-token" not in detail["body"]
    logged = [json.loads(line) for line in (tmp_path / "provider-errors.jsonl").open()]
    assert logged[-1]["body"] == detail["body"]

    task = next(t for t in load_tasks() if t.family == "claims" and t.modality == "text")
    result = type(
        "Result",
        (),
        dict(
            task=task,
            attempt=1,
            score=None,
            cost_usd=0.0,
            turns=1,
            status="errored",
            error_kind="http_error",
            http_status=400,
            error="OpenRouter HTTP 400",
            trajectory=[],
        ),
    )()
    (tmp_path / "failures").mkdir()
    pilot._write_result(tmp_path, result, [], client.errors)
    assert json.loads((tmp_path / "episodes.jsonl").read_text())["provider_errors"] == client.errors


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(502, text="<html>upstream sk-or-v1-fixturesecret failed</html>"),
        httpx.Response(400, json=["not", "an", "object"]),
        httpx.Response(400, json={"error": "plain string"}),
    ],
)
def test_non_json_or_unexpected_error_bodies_are_saved_without_raising(response, monkeypatch):
    monkeypatch.setattr(pilot.time, "sleep", lambda _: None)
    route = Route("fixture/model", "fixture", 10_000, Decimal("0.000001"), Decimal("0.000001"))
    with httpx.Client(transport=httpx.MockTransport(lambda _: response)) as http:
        client = PilotClient(http, [route], Budget(), 10)
        with pytest.raises(ChatCompletionError, match=f"HTTP {response.status_code}"):
            client.complete([], [])
    detail = client.errors[-1]
    assert detail["status"] == response.status_code
    assert detail["provider"] == "fixture"
    assert detail["body"] == pilot.SECRET_PATTERN.sub("[redacted]", response.text)
    assert "fixturesecret" not in detail["body"]
