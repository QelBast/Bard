import pytest

torch = pytest.importorskip("torch")
from bard.model import BardSmall, Config, Step, objective, pack  # noqa: E402
from bard.tokens import EOS, MASK, NOTE, row  # noqa: E402


def test_causal_and_cache():
    torch.manual_seed(7)
    m = BardSmall(Config(width=24, heads=3, layers=2, length=16, dropout=0)).eval()
    samples = [
        dict(context=[row(MASK, track=1)], target=[row(NOTE, pitch=42), row(EOS)]),
        dict(context=[row(MASK)], target=[row(EOS)]),
    ]
    x, y = pack(samples, "cpu", 16)
    logits = m(x)
    assert torch.isfinite(objective(logits, y))
    changed = x.clone()
    changed[0, -1, 6] += 1
    torch.testing.assert_close(m(changed)[:, :-1], logits[:, :-1])
    step = Step(m, 3)
    cache = step.empty()
    with torch.no_grad():
        for i in range(3):
            pred, delta = step(x[:1, i : i + 1], torch.tensor([i]), cache)
            torch.testing.assert_close(pred, logits[:1, i : i + 1])
            cache[:, :, :, :, i : i + 1, :] = delta


def test_empty_answer():
    m = BardSmall(Config(width=24, heads=3, layers=1))
    x, y = pack([dict(context=[row(MASK)], target=[row(EOS)])], "cpu", 8)
    loss = objective(m(x), y)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(m.head.weight.grad).all()
