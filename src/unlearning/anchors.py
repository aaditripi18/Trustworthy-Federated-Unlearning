"""Generic anchors to the original model: controls for the EPU explanation term.

Both are Plain fine-tuning on the remaining clients plus a penalty that pulls the
model towards the frozen ORIGINAL model, but not through its explanations:

  anchor_l2  L = L_task + w * ||theta - theta_o||^2   (L2-SP, Li et al., ICML 2018)
  anchor_kd  L = L_task + w * BCE(sigmoid(z), sigmoid(z_o))   (output distillation,
             as in learning without forgetting, Li and Hoiem 2018, multi-label form)

If either keeps the rollout maps as close to the Original's as EPU does, the
explanation term is not what preserves them. Same data, start, optimiser, step size
and rounds as Plain and EPU; the forgotten client's data are never read. The weight w
is cfg["unlearn"]["anchor_weight"].
"""
from __future__ import annotations

import time

from .methods import register


def _run(kind, cfg, forget_client, original_params, logger=None, dm=None,
         pos_weight=None, lr_schedule=None, on_round_end=None) -> dict:
    from src.federated.client import set_params
    from src.federated.server import run_federated
    from src.models.vit import build_model, resolve_device

    num_clients = cfg["data"]["num_clients"]
    keep = [c for c in range(num_clients) if c != forget_client]
    rounds = cfg["unlearn"].get("finetune_rounds", 2)
    w = float(cfg["unlearn"]["anchor_weight"])
    device = resolve_device(cfg["unlearn"].get("device", "auto"))
    ft_lr = cfg["unlearn"].get("finetune_lr", cfg["federated"]["lr"])   # as Plain and EPU

    import torch
    # building the reference draws random initial weights (then overwritten); keep the
    # global RNG untouched so that, from the same RNG state, w = 0 reproduces Plain exactly.
    # (In run_single the models are trained one after another without reseeding, so each
    # starts from a different RNG state and sees its own shuffle order, as Plain/EPU do.)
    with torch.random.fork_rng(devices=[]):
        reference = build_model(cfg["model"], cfg["data"]["image_size"],
                                cfg["data"]["num_labels"]).to(device)
    set_params(reference, original_params)
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)

    def local_fn(model, loader, global_params, device, logger=None, log_ctx="", log_every=20):
        return local_train_anchor(kind, model, reference, loader, global_params,
                                  epochs=cfg["federated"]["local_epochs"], lr=ft_lr,
                                  weight_decay=cfg["federated"]["weight_decay"], w=w,
                                  device=device, logger=logger, log_ctx=log_ctx,
                                  log_every=log_every, pos_weight=pos_weight)

    if logger:
        logger.info("Unlearn[anchor_%s]: %d rounds on clients %s, w=%.3g, ft_lr=%.1e",
                    kind, rounds, keep, w, ft_lr)
    t0 = time.perf_counter()
    out = run_federated(cfg, logger=logger, include_clients=keep,
                        init_params=original_params, num_rounds=rounds,
                        local_fn=local_fn, dm=dm, on_round_end=on_round_end)
    out["wall_time_s"] = time.perf_counter() - t0
    out["method"] = f"anchor_{kind}"
    out["kept_clients"] = keep
    out["anchor_weight"] = w
    return out


def anchor_penalty(kind, model, reference, x, logits):
    """The anchor term for one batch (differentiable in the model's parameters)."""
    import torch
    import torch.nn.functional as F

    if kind == "l2":
        return sum(((p - q) ** 2).sum()
                   for p, q in zip(model.parameters(), reference.parameters()))
    with torch.no_grad():
        target = torch.sigmoid(reference(x))
    return F.binary_cross_entropy_with_logits(logits, target)


def local_train_anchor(kind, model, reference, loader, global_params, epochs, lr,
                       weight_decay, w, device, logger=None, log_ctx="", log_every=20,
                       pos_weight=None):
    import torch

    from src.eval.engine import _as_tensor, _num_batches
    from src.federated.client import get_params, set_params

    set_params(model, global_params)
    model.to(device)
    model.train()
    pw = None if pos_weight is None else torch.as_tensor(pos_weight, dtype=torch.float32,
                                                         device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pw)          # same task loss as Plain
    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    nb = _num_batches(loader)
    for ep in range(epochs):
        for bi, batch in enumerate(loader, start=1):
            x, y = _as_tensor(batch, device)
            logits = model(x)
            task = criterion(logits, y)
            pen = anchor_penalty(kind, model, reference, x, logits)
            loss = task + w * pen
            optim.zero_grad()
            loss.backward()
            optim.step()
            if logger is not None and (bi % log_every == 0 or bi == nb or bi == 1):
                logger.info("%s [anchor_%s w=%.3g] | epoch %d/%d | batch %d/%s | task %.4f "
                            "| anchor %.4g", log_ctx, kind, w, ep + 1, epochs, bi,
                            "?" if nb is None else nb, float(task.item()), float(pen.item()))
    return get_params(model), len(loader.dataset)


@register("anchor_l2")
def anchor_l2(cfg, forget_client, original_params, **kw) -> dict:
    return _run("l2", cfg, forget_client, original_params, **kw)


@register("anchor_kd")
def anchor_kd(cfg, forget_client, original_params, **kw) -> dict:
    return _run("kd", cfg, forget_client, original_params, **kw)
