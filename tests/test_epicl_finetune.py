from importlib import import_module
from pathlib import Path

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
