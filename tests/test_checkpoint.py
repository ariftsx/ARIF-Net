from importlib import import_module

import numpy as np
import torch

ck = import_module("03_training.checkpoint")


def _train(model, opt, rng, epochs, start=1):
    for _ in range(start, epochs + 1):
        x = torch.as_tensor(rng.normal(size=(8, 3)), dtype=torch.float32)
        loss = torch.nn.functional.dropout(model(x), 0.5).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def test_restore_continues_identically(tmp_path):
    def fresh():
        torch.manual_seed(0)
        m = torch.nn.Linear(3, 1)
        return m, torch.optim.Adam(m.parameters(), lr=0.1), np.random.default_rng(0)

    m1, o1, r1 = fresh()
    _train(m1, o1, r1, 5)
    m2, o2, r2 = fresh()
    _train(m2, o2, r2, 2)
    path = tmp_path / "c_fit1.pt"
    ck.save(path, ck.snapshot(m2, o2, r2, 2, [], [], 0.0))
    m3, o3, r3 = fresh()
    ep, *_ = ck.restore(ck.load(path), m3, o3, r3)
    _train(m3, o3, r3, 5, start=ep + 1)
    assert torch.equal(m1.weight, m3.weight) and torch.equal(m1.bias, m3.bias)


def test_scope_paths_are_sequential(tmp_path):
    with ck.scope(tmp_path / "run"):
        assert ck.next_path().name == "run_fit1.pt"
        assert ck.next_path().name == "run_fit2.pt"
    assert ck.next_path() is None
