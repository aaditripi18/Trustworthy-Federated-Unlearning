"""Journal-version analyses on the saved checkpoints (inference only, no retraining).

Four analyses per seed, for every saved model (Original, Oracle, setting A, setting B,
gradient-ascent baseline; new seeds have setting A and the GA baseline only):

  1. Explanation stability with held-out explainers. EPU is trained to match attention
     rollout, so stability measured with rollout partly measures the training target.
     Two class-specific explainers that EPU never sees are added: the generic attention
     explainability of Chefer et al. (gradient-weighted attention, ICCV 2021) and
     Grad-CAM on the tokens entering the last block. All three are compared with the
     Original's and the Oracle's maps on a larger probe set (first N_PROBE test images).
     The target class of an image is the Original's top finding, the same for every model.
  2. Localisation against the radiologist boxes of BBox_List_2017.csv, on box images of
     the validation and test splits (never trained on): pointing game and energy inside
     the box, with the box's area fraction as the score of a uniform map.
  3. Deletion faithfulness: the most relevant patches of a model's own map are removed
     in steps of 10 % and the probability of the target finding is recorded; the area
     under that curve is compared with the same curve for a random patch order.
  4. Membership audit on the full image set: all training images of the forgotten client
     (members) against all test images (non-members), with the loss, Oracle-calibrated,
     positive-finding and within-finding attacks of compute_forgetting_attacks.py.

Self-checks, written next to the results (matches_log columns):
  * rollout similarity on the first 96 test images must reproduce the logged values;
  * macro-AUROC on the full test split and the loss-attack AUC must reproduce the log.

    python paper/compute_journal_analyses.py --images DIR --bbox BBox_List_2017.csv --models DIR
    python paper/compute_journal_analyses.py --smoke     # local wiring test on the 80 sample images
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from compute_forgetting_attacks import (bce, fast_auc, patient_resamples,  # noqa: E402
                                        summarise, tpr_at_fpr)
from src.data.nih import NIH_LABELS, load_nih_manifest  # noqa: E402
from src.data.partition import partition_by_patient  # noqa: E402
from src.data.synthetic import split_by_patient  # noqa: E402
from src.eval.metrics import multilabel_metrics  # noqa: E402
from src.explain.metrics import cosine_similarity, iou, mse, pearson  # noqa: E402
from src.explain.rollout import attention_rollout, cls_patch_maps  # noqa: E402
from src.models.vit import build_model  # noqa: E402

EXP = ROOT / "ec2_final_run/tfu/experiments"
SAMPLE = ROOT / "ec2_final_run/demo_sample"
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
N_PROBE, N_REPRO, N_DELETE, IOU_THR, EPS = 1000, 96, 200, 0.5, 1e-8
EXPLAINERS = ("rollout", "chefer", "gradcam")
BBOX_NAMES = {"Infiltrate": "Infiltration"}           # box file spelling -> label name
# (setting, config, folder names that may hold it, file names it may have)
MODELS = [
    ("-", "original", None, ["original.pt"]),
    ("-", "oracle", None, ["oracle.pt"]),
    ("A", "finetune_retain", ["settingA", "setting_A", "full_experiment"], ["plain.pt"]),
    ("A", "epu@0.5", ["settingA", "setting_A", "full_experiment"], ["epu_lambda0.5.pt"]),
    ("A", "epu@1", ["settingA", "setting_A", "full_experiment"],
     ["epu_lambda1.0.pt", "epu_lambda1.pt"]),
    ("B", "finetune_retain", ["settingB", "exp_a1"], ["plain.pt"]),
    ("B", "epu@1", ["settingB", "exp_a1"], ["epu_lambda1.pt"]),
    ("B", "epu@10", ["settingB", "exp_a1"], ["epu_lambda10.pt"]),
    ("B", "epu@30", ["settingB", "exp_a1"], ["epu_lambda30.pt"]),
    ("B", "epu@100", ["settingB", "exp_a1"], ["epu_lambda100.pt"]),
    # anchor controls in setting B (scripts/run_anchor.py, default weights)
    *[("B", f"anchor_{k}@{w}", ["settingB_anchor"], [f"anchor_{k}@{w}.pt"])
      for k, ws in (("l2", ("1e-05", "0.0001", "0.001")), ("kd", ("0.1", "1", "10")))
      for w in ws],
    ("GA", "ga_only", None, ["ga_only.pt"]),
    ("GA", "ga", None, ["ga.pt"]),
    ("GA", "ga_epu@1", None, ["ga_epu@1.pt"]),
    # gradient ascent in setting B (setting_b_collaboration/scripts/kaggle_ga_b.py writes
    # .../setting_B/seed_<s>/*.pt); the setting-A GA entries above skip setting_B folders
    ("GB", "ga_only", ["setting_B"], ["ga_only.pt"]),
    ("GB", "ga", ["setting_B"], ["ga.pt"]),
    ("GB", "ga_epu@100", ["setting_B"], ["ga_epu@100.pt"]),
]
PAIR_BASE = {"epu": "finetune_retain", "ga_epu": "ga", "anchor_l2": "finetune_retain",
             "anchor_kd": "finetune_retain"}
# rollout similarity on the first 96 test images: GPU vs the logged GPU run; IoU thresholds
# each map, so one flipped borderline patch moves a 96-image mean by up to ~5e-4
TOL_COS, TOL_IOU, TOL_AUC = 2e-4, 3e-3, 2e-4


# ----------------------------------------------------------------------------- models
def _digest(path):
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def find_models(roots, seed, log, keep=None):
    """{(setting, config): path} for one seed. Original/Oracle are identified by the seed
    recorded inside the checkpoint; the others by folder and file name. Absent models are
    skipped (new seeds have no setting B); a model found twice is an error."""
    found = {}
    pts = sorted({p for r in roots for p in glob.glob(str(Path(r) / "**" / "*.pt"),
                                                       recursive=True)})
    for setting, cfgname, folders, names in MODELS:
        hits = []
        for p in pts:
            pp = Path(p)
            base_model = cfgname in ("original", "oracle")     # may sit at a dataset root
            if pp.name not in names or any("smoke" in part for part in pp.parts) or \
                    (not base_model and pp.parent.name != f"seed_{seed}"):
                continue
            if folders is None:
                if setting == "GA" and "setting_B" in pp.parts[-4:-1]:
                    continue                          # GA in setting B: listed as "GB"
                if cfgname in ("original", "oracle"):
                    ck = torch.load(p, map_location="cpu", weights_only=False)
                    if int(ck["seed"]) != seed:
                        continue
                hits.append(p)
            elif any(f in pp.parts[-4:-1] for f in folders) and "ga_baseline" not in pp.parts:
                hits.append(p)
        # the same file can sit in several input copies; identical content = same checkpoint
        uniq = {_digest(h): h for h in hits} if len(hits) > 1 else {0: h for h in hits}
        if len(uniq) > 1:
            sys.exit(f"seed {seed}: {cfgname} ({setting}) found more than once: {hits}")
        if uniq:
            found[(setting, cfgname)] = next(iter(uniq.values()))
    if keep:                                  # Original and Oracle are always needed
        found = {k: v for k, v in found.items()
                 if k[0] == "-" or re.search(keep, f"{k[0]}/{k[1]}")}
    log(f"seed {seed}: models found " + ", ".join(f"{s}/{c}" for s, c in found))
    for need in (("-", "original"), ("-", "oracle")):
        if need not in found:
            sys.exit(f"seed {seed}: {need[1]} checkpoint not found")
    return found


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m = build_model(dict(cfg["model"], pretrained=False), cfg["data"]["image_size"],
                    cfg["data"]["num_labels"])
    m.load_state_dict(ck["state_dict"])
    for blk in m.blocks:
        if hasattr(blk.attn, "fused_attn"):
            blk.attn.fused_attn = False          # materialise the attention matrices
    return m.to(device).eval()


def to_input(u8, device):
    """uint8 (B,224,224) -> normalised float (B,1,224,224), as src.data.transforms."""
    x = torch.as_tensor(u8, device=device).float() / 255.0
    return ((x - 0.5) / 0.25).unsqueeze(1)


# ----------------------------------------------------------------------------- explainers
def _minmax(maps):
    mn = maps.amin(dim=(1, 2), keepdim=True)
    mx = maps.amax(dim=(1, 2), keepdim=True)
    return (maps - mn) / (mx - mn + EPS)


def explain(model, x, target):
    """rollout, Chefer and Grad-CAM maps (B,14,14) in one forward/backward pass.
    target: (B,) class index used by the two class-specific explainers."""
    attns, store = [], {}

    def keep_attn(_m, inp, _o):
        a = inp[0]
        a.retain_grad()
        attns.append(a)

    def keep_tokens(_m, _i, out):
        out.retain_grad()
        store["tok"] = out

    hs = [b.attn.attn_drop.register_forward_hook(keep_attn) for b in model.blocks]
    hs.append(model.blocks[-1].norm1.register_forward_hook(keep_tokens))
    try:
        with torch.enable_grad():
            x = x.detach().requires_grad_(False)
            model.zero_grad(set_to_none=True)
            logits = model(x)
            logits.gather(1, target[:, None]).sum().backward()
    finally:
        for h in hs:
            h.remove()
    B, n = x.shape[0], attns[0].shape[-1]
    g = int(round((n - 1) ** 0.5))
    # 1. rollout: the project's own NumPy implementation (the evaluated quantity)
    roll = cls_patch_maps(attention_rollout([a.detach().cpu().numpy() for a in attns]), (g, g))
    # 2. Chefer et al. 2021, rule 6: R <- R + mean_h((grad * A)^+) R, starting from I
    R = torch.eye(n, device=x.device).expand(B, n, n).clone()
    for a in attns:
        cam = (a.grad * a).clamp(min=0).mean(dim=1)
        R = R + torch.bmm(cam, R)
    chef = _minmax(R[:, 0, -g * g:].reshape(B, g, g))
    # 3. Grad-CAM on the patch tokens entering the last block
    tok, gt = store["tok"][:, -g * g:], store["tok"].grad[:, -g * g:]
    gc = F.relu((tok * gt.mean(dim=1, keepdim=True)).sum(-1)).reshape(B, g, g)
    gc = _minmax(gc)
    model.zero_grad(set_to_none=True)
    return {"rollout": roll.astype(np.float32),
            "chefer": chef.detach().cpu().numpy().astype(np.float32),
            "gradcam": gc.detach().cpu().numpy().astype(np.float32)}, logits.detach()


def explain_all(model, u8, target, device, bs=32):
    out = {k: [] for k in EXPLAINERS}
    for i in range(0, len(u8), bs):
        maps, _ = explain(model, to_input(u8[i:i + bs], device),
                          torch.as_tensor(target[i:i + bs], device=device))
        for k in EXPLAINERS:
            out[k].append(maps[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def predict(model, u8, device, bs=128):
    out = []
    with torch.no_grad():
        for i in range(0, len(u8), bs):
            out.append(torch.sigmoid(model(to_input(u8[i:i + bs], device))).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def per_image_similarity(a, b):
    """(N,4) array of cosine, Pearson, IoU, MSE for paired maps."""
    return np.array([[cosine_similarity(x, y), pearson(x, y), iou(x, y, IOU_THR), mse(x, y)]
                     for x, y in zip(a, b)])


# ----------------------------------------------------------------------------- localisation
def box_masks(boxes, sizes, n_img):
    """boxes: rows (img_index, x, y, w, h) in original pixels -> (n_img,224,224) bool union."""
    masks = np.zeros((n_img, 224, 224), bool)
    for i, x, y, w, h in boxes:
        W, H = sizes[i]
        x0, x1 = int(np.floor(x * 224 / W)), int(np.ceil((x + w) * 224 / W))
        y0, y1 = int(np.floor(y * 224 / H)), int(np.ceil((y + h) * 224 / H))
        masks[i, max(y0, 0):min(y1, 224), max(x0, 0):min(x1, 224)] = True
    return masks


def localisation(maps, masks):
    up = F.interpolate(torch.as_tensor(maps)[:, None], size=224, mode="bilinear",
                       align_corners=False)[:, 0].numpy()
    flat = up.reshape(len(up), -1)
    hit = masks.reshape(len(up), -1)[np.arange(len(up)), flat.argmax(1)]
    energy = (up * masks).sum((1, 2)) / (up.sum((1, 2)) + EPS)
    return hit.astype(float), energy


# ----------------------------------------------------------------------------- deletion
def deletion_curve(model, u8, maps, target, device, order="map", seed=0, steps=10, bs=50):
    """Mean probability of the target finding as the top-ranked patches are set to the
    normalised value 0 (grey); returns the curve over 0..100 % of the 196 patches."""
    rng = np.random.default_rng(seed)
    n, g = len(u8), maps.shape[-1]
    rank = (np.argsort(-maps.reshape(n, -1), axis=1) if order == "map"
            else np.stack([rng.permutation(g * g) for _ in range(n)]))
    curve = []
    for s in range(steps + 1):
        k = int(round(s * g * g / steps))
        probs = []
        for i in range(0, n, bs):
            x = to_input(u8[i:i + bs], device)
            keep = torch.ones(len(x), g * g, device=device)
            if k:
                keep.scatter_(1, torch.as_tensor(rank[i:i + bs, :k], device=device), 0.0)
            keep = keep.reshape(-1, 1, g, g)
            keep = F.interpolate(keep, scale_factor=224 // g, mode="nearest")
            with torch.no_grad():
                p = torch.sigmoid(model(x * keep))
            probs.append(p.gather(1, torch.as_tensor(target[i:i + bs], device=device)[:, None])
                         .cpu().numpy()[:, 0])
        curve.append(np.concatenate(probs).mean())
    return np.array(curve)


# ----------------------------------------------------------------------------- data
def load_images(img_dir, ids, threads=8):
    from PIL import Image

    def one(i):
        with Image.open(Path(img_dir) / i) as im:
            size = im.size
            arr = np.asarray(im.convert("L").resize((224, 224), Image.BILINEAR), dtype=np.uint8)
        return arr, size

    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(one, ids))
    return np.stack([r[0] for r in res]), [r[1] for r in res]


def logged_reference(paths):
    """(seed, setting, config) -> logged values used by the self-checks."""
    ref = {}

    def put(seed, setting, config, **vals):
        d = ref.setdefault((int(seed), setting, config), {})
        d.update({k: float(v) for k, v in vals.items() if pd.notna(v)})

    def files(key):                       # a path or a list of paths (new seeds, anchors)
        v = paths.get(key) or []
        return [f for f in ([v] if isinstance(v, str) else v) if Path(f).exists()]

    for setting, key in (("A", "A"), ("A", "A_extra"), ("B", "B"), ("B", "B_extra")):
        for f in files(key):
            for r in pd.read_csv(f).itertuples():
                s = "-" if r.config in ("original", "oracle") else setting
                cols = {k: getattr(r, k) for k in ("macro_auc", "mia_auc", "expl_cos_to_oracle",
                                                   "expl_iou_to_oracle", "expl_cos_to_original",
                                                   "expl_iou_to_original") if hasattr(r, k)}
                put(r.seed, s, r.config, **cols)
    f = paths.get("A_stab")
    if f and Path(f).exists():
        for r in pd.read_csv(f).itertuples():
            s = "-" if r.config in ("original", "oracle") else "A"
            put(r.seed, s, r.config, expl_cos_to_original=r.expl_cos_to_original,
                expl_iou_to_original=r.expl_iou_to_original)
    for key, ga_setting in (("GA", "GA"), ("GA_extra", "GA"), ("GB", "GB")):
        for f in files(key):
            for r in pd.read_csv(f).itertuples():
                # ga_results.csv rows carry the repair setting; A-only files are unaffected
                st = getattr(r, "setting", "A")
                if r.config.startswith("ga") and st == ("B" if ga_setting == "GB" else "A"):
                    put(r.seed, ga_setting, r.config, **{k: getattr(r, k) for k in (
                        "macro_auc", "mia_auc", "expl_cos_to_oracle", "expl_iou_to_oracle",
                        "expl_cos_to_original", "expl_iou_to_original")})
    return ref


# ----------------------------------------------------------------------------- main
def run_seed(seed, args, base, bbox, ref, out, log):
    device = args.device
    img_dir = Path(args.images)
    m = split_by_patient(base.copy(), 0.15, 0.15, seed)
    part = partition_by_patient(m[m.split == "train"], 5, 0.5, seed, scheme="dirichlet")
    present = (lambda ids: [i for i in ids if (img_dir / i).exists()]) if args.smoke else \
        (lambda ids: list(ids))
    test_ids = list(m[m.split == "test"].image_id)
    probe = present(test_ids)[:args.n_probe]
    members = present(part["client_to_images"][0])
    nonmembers = present(test_ids)
    held = set(m[m.split.isin(["val", "test"])].image_id)
    bb = bbox[bbox.image_id.isin(held)]
    bb = bb[bb.image_id.isin(present(bb.image_id))]
    if args.smoke:
        members, nonmembers = members[:40], nonmembers[:40]
    log(f"seed {seed}: {len(probe)} probe images, {bb.image_id.nunique()} box images "
        f"({len(bb)} boxes), {len(members)} members, {len(nonmembers)} non-members")
    models = find_models(args.models, seed, log, args.keep)

    t0 = time.time()
    probe_u8, _ = load_images(img_dir, probe)
    box_ids = sorted(bb.image_id.unique())
    box_u8, box_sizes = load_images(img_dir, box_ids) if box_ids else (np.zeros((0, 224, 224),
                                                                               np.uint8), [])
    mia_ids = members + nonmembers
    mia_u8, _ = load_images(img_dir, mia_ids)
    log(f"seed {seed}: images loaded in {time.time() - t0:.0f}s")
    idx = m.set_index("image_id")
    lab = [f"label_{i}" for i in range(14)]
    y_mia = idx.loc[mia_ids][lab].to_numpy(np.float64)
    member = np.r_[np.ones(len(members)), np.zeros(len(nonmembers))]
    pid = idx.loc[mia_ids]["patient_id"].to_numpy()
    assert not set(pid[member == 1]) & set(pid[member == 0]), "patient in both groups"
    test_mask = member == 0

    # one row per (box image, finding): union of that finding's boxes on the image
    pos = {i: k for k, i in enumerate(box_ids)}
    bb_rows = bb.groupby(["image_id", "finding"])
    box_keys = list(bb_rows.groups)
    box_img = np.array([pos[i] for i, _ in box_keys], int)
    box_cls = np.array([NIH_LABELS.index(f) for _, f in box_keys], int)
    box_mask = np.stack([box_masks([(0, r.x, r.y, r.w, r.h) for r in g.itertuples()],
                                   [box_sizes[pos[i]]], 1)[0]
                         for (i, f), g in bb_rows]) if box_keys else np.zeros((0, 224, 224), bool)

    # target finding per probe image: the Original's top finding (same for every model)
    orig = load_model(models[("-", "original")], device)
    with torch.no_grad():
        target = np.concatenate([orig(to_input(probe_u8[i:i + 128], device)).argmax(1).cpu()
                                 .numpy() for i in range(0, len(probe_u8), 128)])
    del orig

    maps, probs, rows = {}, {}, {"sim": [], "loc": [], "del": [], "util": []}
    for key, path in models.items():
        t1 = time.time()
        model = load_model(path, device)
        maps[key] = explain_all(model, probe_u8, target, device)
        bmaps = explain_all(model, box_u8[box_img], box_cls, device) if len(box_img) else None
        probs[key] = predict(model, mia_u8, device)
        # utility on the full test split (self-check against the log)
        u = multilabel_metrics(y_mia[test_mask], probs[key][test_mask])
        loss_auc = fast_auc(member, -bce(y_mia, probs[key]).mean(1))
        lg = ref.get((seed, *key), {})
        rows["util"].append({"seed": seed, "setting": key[0], "config": key[1],
                             "macro_auc": u["macro_auc"], "mAP": u["mAP"],
                             "loss_mia_auc": loss_auc,
                             "logged_macro_auc": lg.get("macro_auc", np.nan),
                             "logged_mia_auc": lg.get("mia_auc", np.nan)})
        # localisation against the radiologist boxes
        if bmaps is not None:
            for ex in EXPLAINERS:
                hit, energy = localisation(bmaps[ex], box_mask)
                for f in sorted(set(box_cls)) + [None]:
                    sel = np.ones(len(hit), bool) if f is None else box_cls == f
                    rows["loc"].append({
                        "seed": seed, "setting": key[0], "config": key[1], "explainer": ex,
                        "finding": "all" if f is None else NIH_LABELS[f], "n_boxes": int(sel.sum()),
                        "pointing": hit[sel].mean(), "energy": energy[sel].mean(),
                        "uniform_energy": box_mask[sel].mean()})
        # deletion faithfulness of the model's own maps
        nd = min(args.n_delete, len(probe_u8))
        for ex in ("rollout", "chefer"):
            c_map = deletion_curve(model, probe_u8[:nd], maps[key][ex][:nd], target[:nd], device)
            c_rnd = deletion_curve(model, probe_u8[:nd], maps[key][ex][:nd], target[:nd], device,
                                   order="random", seed=seed)
            rows["del"].append({"seed": seed, "setting": key[0], "config": key[1],
                                "explainer": ex, "n": nd, "deletion_auc": _trapz(c_map, dx=0.1),
                                "random_auc": _trapz(c_rnd, dx=0.1),
                                "curve": json.dumps(np.round(c_map, 5).tolist())})
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        log(f"  {key[0]}/{key[1]}: macro-AUROC {u['macro_auc']:.4f} (log "
            f"{lg.get('macro_auc', float('nan')):.4f}) | {time.time() - t1:.0f}s")

    # explanation similarity to both references, per explainer; per-image values kept
    per_image = {}
    for key in models:
        for ex in EXPLAINERS:
            r = {"seed": seed, "setting": key[0], "config": key[1], "explainer": ex,
                 "n_probe": len(probe)}
            for refname in ("original", "oracle"):
                s = per_image_similarity(maps[key][ex], maps[("-", refname)][ex])
                per_image[f"{key[0]}|{key[1]}|{ex}|{refname}"] = s.astype(np.float32)
                for j, mname in enumerate(("cos", "pearson", "iou", "mse")):
                    r[f"{mname}_to_{refname}"] = s[:, j].mean()
                if ex == "rollout":                         # reproduction of the logged run
                    s96 = s[:N_REPRO]
                    r[f"cos96_to_{refname}"], r[f"iou96_to_{refname}"] = s96[:, 0].mean(), \
                        s96[:, 2].mean()
            rows["sim"].append(r)
    np.savez_compressed(out / f"per_image_similarity_seed{seed}.npz", **per_image)
    np.savez_compressed(out / f"maps_seed{seed}.npz", probe=np.array(probe), target=target,
                        **{f"{k[0]}|{k[1]}|{ex}": maps[k][ex][:N_REPRO].astype(np.float16)
                           for k in maps for ex in EXPLAINERS})

    # membership audit on the full image set
    losses = {k: bce(y_mia, p) for k, p in probs.items()}
    rng = np.random.default_rng(seed)
    boots = patient_resamples(member, pid, rng, n=args.n_boot)
    l_or = losses[("-", "oracle")]
    haspos = y_mia.sum(1) > 0
    pos_score, mia_rows = {}, []
    for key, l in losses.items():
        row = {"seed": seed, "setting": key[0], "config": key[1], "n_members": len(members),
               "n_nonmembers": len(nonmembers),
               "n_member_patients": len(set(pid[member == 1])),
               "n_nonmember_patients": len(set(pid[member == 0]))}
        r, _ = summarise(member, -l.mean(1), boots)
        row.update({f"loss_{k}": v for k, v in r.items()})
        if key[1] != "oracle":
            r, _ = summarise(member, l_or.mean(1) - l.mean(1), boots)
            row.update({f"calibrated_{k}": v for k, v in r.items()})
            d = np.zeros(len(member))
            d[haspos] = ((l_or - l) * y_mia).sum(1)[haspos] / y_mia.sum(1)[haspos]
            r, _ = summarise(member, d, boots, keep=haspos)
            row.update({f"positive_{k}": v for k, v in r.items()})
            pos_score[key] = d
            aucs, ws = [], []
            for c in range(14):
                pc = y_mia[:, c] == 1
                n1 = int(member[pc].sum()); n0 = int(pc.sum()) - n1
                if n1 >= 15 and n0 >= 15:
                    aucs.append(fast_auc(member[pc], (l_or[:, c] - l[:, c])[pc]))
                    ws.append(min(n1, n0))
            row.update({"within_finding_auc": float(np.average(aucs, weights=ws)) if aucs
                        else np.nan, "n_findings_used": len(aucs)})
        mia_rows.append(row)
    hb = [b[haspos[b]] for b in boots]
    for row in mia_rows:
        key = (row["setting"], row["config"])
        if key not in pos_score or key[1] == "original":
            continue
        for other, tag in [(("-", "original"), "original")] + (
                [((key[0], PAIR_BASE[key[1].split("@")[0]]), "plain")]
                if key[1].split("@")[0] in PAIR_BASE and
                (key[0], PAIR_BASE[key[1].split("@")[0]]) in pos_score else []):
            da = [fast_auc(member[k], pos_score[key][k]) - fast_auc(member[k], pos_score[other][k])
                  for k in hb]
            row[f"pos_minus_{tag}"] = fast_auc(member[haspos], pos_score[key][haspos]) - \
                fast_auc(member[haspos], pos_score[other][haspos])
            row[f"pos_minus_{tag}_lo"], row[f"pos_minus_{tag}_hi"] = np.percentile(da, [2.5, 97.5])
            if tag == "plain":
                f = lambda k, mm: tpr_at_fpr(member[k], pos_score[mm][k])  # noqa: E731
                dt = [f(k, key) - f(k, other) for k in hb]
                row["tpr_minus_plain"] = f(haspos, key) - f(haspos, other)
                row["tpr_minus_plain_lo"], row["tpr_minus_plain_hi"] = np.percentile(dt, [2.5, 97.5])
    rows["mia"] = mia_rows

    # self-checks against the logged run
    sim = pd.DataFrame(rows["sim"])
    util = pd.DataFrame(rows["util"])
    checks = []
    for r in sim[sim.explainer == "rollout"].itertuples():
        lg = ref.get((seed, r.setting, r.config), {})
        for refname in ("original", "oracle"):
            for metric, tol in (("cos", TOL_COS), ("iou", TOL_IOU)):
                v = lg.get(f"expl_{metric}_to_{refname}")
                if v is not None:
                    got = getattr(r, f"{metric}96_to_{refname}")
                    checks.append({"seed": seed, "setting": r.setting, "config": r.config,
                                   "quantity": f"rollout {metric} to {refname} (96 probes)",
                                   "logged": v, "recomputed": got, "ok": abs(got - v) < tol})
    for r in util.itertuples():
        for q, got, v in (("macro_auc", r.macro_auc, r.logged_macro_auc),
                          ("loss MIA AUC", r.loss_mia_auc, r.logged_mia_auc)):
            if pd.notna(v):
                checks.append({"seed": seed, "setting": r.setting, "config": r.config,
                               "quantity": q, "logged": v, "recomputed": got,
                               "ok": abs(got - v) < TOL_AUC})
    rows["checks"] = checks
    bad = [c for c in checks if not c["ok"]]
    log(f"seed {seed}: {len(checks)} self-checks, {len(bad)} mismatch(es)")
    for c in bad:
        log(f"  MISMATCH {c}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(SAMPLE / "images"))
    ap.add_argument("--labels", default=str(SAMPLE / "Data_Entry_2017_v2020.csv"))
    ap.add_argument("--bbox", default=None, help="BBox_List_2017.csv")
    ap.add_argument("--models", nargs="+", default=[str(EXP)])
    ap.add_argument("--logged", default=None, help="JSON {A, B, A_stab, GA: csv paths}")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--out", default=str(ROOT / "paper" / "journal"))
    ap.add_argument("--n-probe", type=int, default=N_PROBE)
    ap.add_argument("--n-delete", type=int, default=N_DELETE)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--keep", default=None,
                    help='regex on "setting/config" selecting the models to analyse, e.g. "^B/"')
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out + ("_smoke" if args.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    if args.smoke:
        args.n_probe, args.n_delete, args.n_boot = 8, 4, 20
    paths = json.loads(Path(args.logged).read_text()) if args.logged else {
        "A": str(EXP / "full_experiment/final_results.csv"),
        "B": str(EXP / "exp_a1/final_results.csv"),
        "A_stab": str(ROOT / "paper/setting_a_stability.csv"),
        "GA": str(ROOT / "paper/ga_results.csv")}
    ref = logged_reference(paths)
    base = load_nih_manifest(args.labels)
    if args.bbox:
        bx = pd.read_csv(args.bbox)
        bx = bx.iloc[:, :6]
        bx.columns = ["image_id", "finding", "x", "y", "w", "h"]
        bx["finding"] = bx.finding.replace(BBOX_NAMES)
        assert bx.finding.isin(NIH_LABELS).all(), set(bx.finding) - set(NIH_LABELS)
    else:
        bx = pd.DataFrame(columns=["image_id", "finding", "x", "y", "w", "h"])
    log(f"device {args.device}; {len(base)} labelled images; {len(bx)} boxes; seeds {args.seeds}")
    for seed in [int(s) for s in args.seeds.split(",")]:
        rows = run_seed(seed, args, base, bx, ref, out, log)
        for name, r in rows.items():
            f = out / f"{name}_seed{seed}.csv"
            pd.DataFrame(r).to_csv(f, index=False)
        log(f"seed {seed}: written to {out}")
    log("JOURNAL ANALYSES OK")


if __name__ == "__main__":
    main()
