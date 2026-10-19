"""Anchor controls (L2 to theta_o, output distillation): registration, penalty values,
weight 0 equals Plain, a strong anchor stays closer to theta_o, and run_single wiring."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.unlearning.methods import available_methods, get_method  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def _cfg():
    cfg = load_config(REPO_ROOT / "configs" / "data.yaml")
    for name in ("model", "federated", "unlearn"):
        cfg.update(load_config(REPO_ROOT / "configs" / f"{name}.yaml"))
    cfg["data"]["num_clients"] = 3
    cfg["federated"]["num_rounds"] = 1
    cfg["federated"]["local_epochs"] = 1
    cfg["unlearn"]["forget_client"] = 0
    cfg["unlearn"]["finetune_rounds"] = 1
    cfg["unlearn"]["finetune_lr"] = 1e-3
    return cfg


def _dist2(params, ref):
    import numpy as np
    return float(sum(((np.asarray(a, float) - np.asarray(b, float)) ** 2).sum()
                     for a, b in zip(params, ref)))


def test_anchors_are_registered():
    assert {"anchor_l2", "anchor_kd"} <= set(available_methods())


def test_penalties_are_zero_at_the_reference_and_positive_away_from_it():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from src.models.vit import build_model
    from src.unlearning.anchors import anchor_penalty

    cfg = _cfg()
    torch.manual_seed(0)
    ref = build_model(cfg["model"], cfg["data"]["image_size"], cfg["data"]["num_labels"]).eval()
    model = build_model(cfg["model"], cfg["data"]["image_size"], cfg["data"]["num_labels"])
    model.load_state_dict(ref.state_dict())
    x = torch.randn(4, cfg["model"].get("in_chans", 1), cfg["data"]["image_size"],
                    cfg["data"]["image_size"])
    assert float(anchor_penalty("l2", model, ref, x, model(x))) == 0.0
    kd0 = float(anchor_penalty("kd", model, ref, x, model(x)))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    assert float(anchor_penalty("l2", model, ref, x, model(x))) > 0.0
    assert float(anchor_penalty("kd", model, ref, x, model(x))) > kd0   # BCE minimal at target


@pytest.mark.parametrize("method", ["anchor_l2", "anchor_kd"])
def test_weight_zero_equals_plain_and_strong_anchor_stays_closer(method):
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from src.federated.client import get_params
    from src.federated.server import run_federated
    from src.utils.seed import set_seed

    cfg = _cfg()
    base = run_federated(cfg)
    orig = get_params(base["model"])
    set_seed(1)
    plain = get_method("finetune_retain")(cfg, 0, orig, lr_schedule=lambda r: 1e-3)
    out = {}
    for w in (0.0, 100.0 if method == "anchor_kd" else 1.0):
        cfg["unlearn"]["anchor_weight"] = w
        set_seed(1)
        out[w] = get_method(method)(cfg, 0, orig)
        assert out[w]["method"] == method and out[w]["kept_clients"] == [1, 2]
    assert _dist2(out[0.0]["global_params"], orig) == pytest.approx(
        _dist2(plain["global_params"], orig), rel=1e-4)        # w = 0 is Plain
    if method == "anchor_l2":                                   # the anchor holds: in weights,
        dist = lambda r: _dist2(r["global_params"], orig)       # noqa: E731
    else:                                                       # or in outputs for distillation
        import torch
        from src.data.dataset import build_datamodule
        from src.eval.engine import _as_tensor
        x = torch.cat([_as_tensor(b, "cpu")[0] for b in build_datamodule(cfg)["clients"][1]])

        def dist(r):
            with torch.no_grad():
                return float((torch.sigmoid(r["model"].eval()(x)) -
                              torch.sigmoid(base["model"].eval()(x))).abs().mean())
    assert dist(out[max(out)]) < dist(out[0.0])


def test_run_single_runs_anchor_extras():
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from src.eval.experiment import run_single

    cfg = _cfg()
    cfg.update(load_config(REPO_ROOT / "configs" / "explain.yaml"))
    cfg["explain"]["num_probe_images"] = 4
    cfg["federated"]["early_stop_patience"] = 99
    extra = [{"label": "anchor_l2@0.1", "method": "anchor_l2", "rounds": 1, "anchor_weight": 0.1},
             {"label": "anchor_kd@1", "method": "anchor_kd", "rounds": 1, "anchor_weight": 1.0}]
    res = run_single(cfg, 42, [], extra=extra, standard=False)
    assert [r["config"] for r in res] == ["original", "oracle", "anchor_l2@0.1", "anchor_kd@1"]
    assert all("expl_iou_to_original" in r and "mia_auc" in r for r in res)
