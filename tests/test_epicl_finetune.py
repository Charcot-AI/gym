from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("scripts.epicl_finetune")


def test_gate_requires_both_controls_at_both_contexts(pilot):
    np = pytest.importorskip("numpy")
    base = {n: np.tile([0.8, 1.0], (4, pilot.SCENARIOS, 1)) for n in pilot.CONTEXTS}
    tuned = {n: np.add(scores, [0.01, -0.10]) for n, scores in base.items()}
    tuned[3] = base[3]
    assert pilot.report_gate(tuned, base, base)["go"]
    tuned[12] = base[12] + [-0.03, -0.10]
    assert not pilot.report_gate(tuned, base, base)["go"]


def test_gate_rejects_a_single_test_seed_group(pilot):
    np = pytest.importorskip("numpy")
    base = {n: np.tile([0.8, 1.0], (1, pilot.SCENARIOS, 1)) for n in pilot.CONTEXTS}
    tuned = {n: np.add(scores, [0.01, -0.10]) for n, scores in base.items()}
    with pytest.raises(ValueError, match="at least 2 test seed groups"):
        pilot.report_gate(tuned, base, base)


def test_differentiable_kernel_matches_public_epicl(pilot):
    torch = pytest.importorskip("torch")
    gp = pytest.importorskip("epicl.gp")
    phi = torch.tensor([[1.0, 0.0], [0.3, 0.3]], requires_grad=True)
    amplitude = torch.tensor([0.5, 1.0], requires_grad=True)
    kernel = pilot.differentiable_kernel(phi, amplitude)
    torch.testing.assert_close(kernel.detach(), gp.kernel(phi.detach(), amplitude.detach()))
    kernel.sum().backward()
    assert torch.isfinite(phi.grad).all()
    assert torch.isfinite(amplitude.grad).all()


def test_dp_prior_spans_both_shifted_regimes(pilot):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    steps = [pilot.dp_parameters(0, rng).a1c.step for _ in range(400)]
    default = pilot.clinical.Parameters().a1c.step
    assert min(steps) < 0.7 * default and max(steps) > 1.8 * default
    cohort = pilot.dp_parameters(3, rng)
    assert 35 <= cohort.min_age <= 65 and all(1 <= delay <= 3 for delay in cohort.delays)


def test_lora_starts_at_the_public_weights(pilot):
    torch = pytest.importorskip("torch")
    layer = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2))
    head = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    net = SimpleNamespace(frozen=[layer], tail=SimpleNamespace(layers=[head]))
    x = torch.randn(5, 4)
    before = head(layer(x)).detach()
    adapters = pilot.add_lora(net, 2)
    torch.testing.assert_close(head(layer(x)), before)
    assert len(adapters) == 8
    head(layer(x)).sum().backward()
    assert all(p.grad is not None for p in adapters)


def test_joint_loss_averages_single_truth_rows(pilot):
    torch = pytest.importorskip("torch")
    epicl = pytest.importorskip("epicl")
    model = epicl.EpICLRegressor(size="small", n_estimators=1, device="cpu", random_state=0)
    world = pilot.make_world(1, pilot.SPLITS["train"])
    rows = world.truth[:2]
    with torch.no_grad(), patch.object(epicl.gp, "kernel", pilot.differentiable_kernel):
        joint = pilot.joint_loss(model, world, 6, rows)
        single = [pilot.joint_loss(model, world, 6, row) for row in rows]
    torch.testing.assert_close(joint, torch.stack(single).mean())
