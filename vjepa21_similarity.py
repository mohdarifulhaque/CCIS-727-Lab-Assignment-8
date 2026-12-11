"""
Lab Assignment 8 - A Minimal World Model Project
V-JEPA 2.1 (distilled ViT-B/16, 384 px) frozen-feature image similarity.

Question: does the pretrained V-JEPA 2.1 representation place two views of the
same object closer together than a different object?

Pipeline (inference only, frozen weights):
    image -> resize 438 + center-crop 384 + ImageNet normalisation
          -> 2D image tokenizer (16x16 conv patch embedding, 24x24 = 576 tokens)
          -> + image-modality embedding, 3D RoPE inside attention
          -> ViT-B encoder (12 blocks, width 768), final LayerNorm
          -> mean-pool the 576 patch tokens -> 768-d vector
          -> cosine similarity

Controls on the same three inputs:
    * pixel space: cosine of the flattened preprocessed tensors (3x384x384)
    * random-init: the same encoder architecture with untrained weights (seed 0)

Run from the Assignment8 folder:
    python vjepa21_similarity.py            # writes outputs/ and outputs/figures/
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- configuration
MODEL_FAMILY = "V-JEPA 2.1"
HUB_ENTRY = "vjepa2_1_vit_base_384"          # name in the repo's hubconf.py
ARCH = "ViT-B/16 (80M), distilled from V-JEPA 2.1 ViT-G"
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
CHECKPOINT_KEY = "ema_encoder"               # key used by the repo's hub loader for this model
REPO_URL = "https://github.com/facebookresearch/vjepa2"
REPO_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"   # pinned commit (2026-03-23)
REPO_DIR = Path(os.environ.get("VJEPA2_REPO", HERE / "external" / "vjepa2"))

IMG_SIZE = 384                                # resolution of this checkpoint
RESIZE_SIZE = int(IMG_SIZE * 256 / 224)       # 438, same as the repo's image eval transform
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH = 16
SEED = 0

INPUTS = [  # (short label, file, description)
    ("A", "inputs/A_motorcycle_view1.png", "motorcycle, view 1 (left camera)"),
    ("B", "inputs/B_motorcycle_view2.png", "same motorcycle, view 2 (right camera)"),
    ("C", "inputs/C_cat.png", "different object (cat)"),
]
PAIRS = [("A", "B"), ("A", "C"), ("B", "C")]

OUT_DIR = HERE / "outputs"
FIG_DIR = OUT_DIR / "figures"


# ---------------------------------------------------------------- preprocessing
def build_transform():
    """Eval transform copied from the repo (evals/image_classification_frozen/eval.py):
    Resize(int(img_size*256/224)) -> CenterCrop(img_size) -> ToTensor -> Normalize(ImageNet)."""
    return transforms.Compose([
        transforms.Resize(size=RESIZE_SIZE),
        transforms.CenterCrop(size=IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_inputs(transform=None):
    """Returns (labels, list of PIL originals, tensor [N,3,384,384])."""
    transform = transform or build_transform()
    labels, pils, tens = [], [], []
    for lab, rel, _ in INPUTS:
        im = Image.open(HERE / rel).convert("RGB")
        labels.append(lab)
        pils.append(im)
        tens.append(transform(im))
    return labels, pils, torch.stack(tens)


def denormalize(x: torch.Tensor) -> np.ndarray:
    """[3,H,W] normalised tensor -> HxWx3 uint8 image (for display)."""
    m = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x * s + m).clamp(0, 1).permute(1, 2, 0).mul(255).byte().numpy()


# ---------------------------------------------------------------- model loading
def _import_repo():
    if not (REPO_DIR / "src" / "hub" / "backbones.py").exists():
        raise FileNotFoundError(
            f"V-JEPA 2 repository not found at {REPO_DIR}. Run ./setup_env.sh "
            f"(or: git clone {REPO_URL} {REPO_DIR} && git -C {REPO_DIR} checkout {REPO_COMMIT})")
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    from src.hub import backbones  # noqa: E402  (official repo code)
    return backbones


def repo_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown (not a git checkout)"


def build_encoder(seed: int | None = None):
    """Build the V-JEPA 2.1 ViT-B encoder exactly as the repo's hub entry does, without weights.

    The hub function also builds the predictor; it is only needed for pretraining, so it is
    discarded here (we report its size for the architecture notes)."""
    backbones = _import_repo()
    if seed is not None:
        torch.manual_seed(seed)
    encoder, predictor = getattr(backbones, HUB_ENTRY)(pretrained=False)
    n_pred = sum(p.numel() for p in predictor.parameters())
    del predictor
    return encoder, n_pred


def checkpoint_path() -> Path:
    hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
    return hub_dir / Path(CHECKPOINT_URL).name


def download_checkpoint() -> Path:
    """Download the official checkpoint once into torch's hub cache (~/.cache/torch/hub/checkpoints).

    Note: at the pinned commit the repo's src/hub/backbones.py has VJEPA_BASE_URL set to
    'http://localhost:8300' (a testing setting), so torch.hub.load(..., pretrained=True) fails.
    We therefore download from the official URL listed in the repo README ourselves."""
    path = Path(os.environ.get("VJEPA21_CKPT", checkpoint_path()))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {CHECKPOINT_URL}\n  -> {path}")
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(path), progress=True)
    return path


def sha256(path: Path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _clean_keys(sd: dict) -> dict:
    # same cleaning as src/hub/backbones.py::_clean_backbone_key
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}


def load_pretrained_encoder(device="cpu"):
    """Returns (encoder in eval mode on device, info dict)."""
    encoder, n_pred = build_encoder()
    path = download_checkpoint()
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # older pickles may hold non-tensor objects
        print(f"weights_only load failed ({type(e).__name__}); retrying with weights_only=False "
              f"(file downloaded from the official Meta URL)")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    keys = sorted(ckpt.keys())
    sd = _clean_keys(ckpt[CHECKPOINT_KEY])
    try:
        msg = encoder.load_state_dict(sd, strict=True)
        strict = True
    except RuntimeError:
        msg = encoder.load_state_dict(sd, strict=False)
        strict = False
        if msg.missing_keys:
            raise RuntimeError(f"Encoder weights missing from checkpoint: {msg.missing_keys[:10]}")
    del ckpt, sd
    encoder.eval().requires_grad_(False).to(device)
    info = {
        "checkpoint_path": str(path),
        "checkpoint_bytes": path.stat().st_size,
        "checkpoint_sha256": sha256(path),
        "checkpoint_top_level_keys": keys,
        "checkpoint_key_used": CHECKPOINT_KEY,
        "load_strict": strict,
        "missing_keys": list(msg.missing_keys),
        "unexpected_keys": list(msg.unexpected_keys),
        "encoder_params": sum(p.numel() for p in encoder.parameters()),
        "predictor_params_not_used": n_pred,
    }
    return encoder, info


def random_init_encoder(device="cpu"):
    encoder, _ = build_encoder(seed=SEED)
    return encoder.eval().requires_grad_(False).to(device)


# ---------------------------------------------------------------- features & similarity
@torch.inference_mode()
def extract_tokens(encoder, x: torch.Tensor, device="cpu") -> torch.Tensor:
    """x: [N,3,H,W] -> patch tokens [N, (H/16)*(W/16), D].

    The image is given as [N,3,1,H,W]; with img_temporal_dim_size=1 the V-JEPA 2.1 encoder
    routes it through the 2D image tokenizer (patch_embed_img) and adds the image-modality
    embedding, which is how the paper processes single images."""
    assert not encoder.training, "encoder must be in eval mode"
    return encoder(x.unsqueeze(2).to(device)).float().cpu()


def pool(tokens: torch.Tensor) -> torch.Tensor:
    """Mean over patch tokens (the model has no [CLS] token)."""
    return tokens.mean(dim=1)


def cosine_matrix(v: torch.Tensor) -> np.ndarray:
    v = F.normalize(v.flatten(1).double(), dim=1)
    return (v @ v.T).numpy()


def pair_values(M: np.ndarray, labels) -> dict:
    idx = {l: i for i, l in enumerate(labels)}
    return {f"{a}-{b}": float(M[idx[a], idx[b]]) for a, b in PAIRS}


def margin(vals: dict) -> float:
    """sim(same object) - max(sim(different object)). Positive = same object is closer."""
    return vals["A-B"] - max(vals["A-C"], vals["B-C"])


def distance_ratio(vals: dict) -> float:
    """(1 - sim(A,B)) / (1 - max(sim(A,C), sim(B,C))): cosine distance of the same-object pair
    divided by the smallest different-object distance. < 1 means the same object is closer.
    Unlike the margin, it does not depend on how tightly a model packs all cosines near 1, so it
    can be compared across pixels, random-init and pretrained features."""
    return (1 - vals["A-B"]) / (1 - max(vals["A-C"], vals["B-C"]))


def pca_rgb(token_list, grid: int, n=3):
    """Joint PCA on all images' patch tokens -> list of [grid,grid,3] images in [0,1]."""
    X = torch.cat([t for t in token_list]).double()
    X = X - X.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(X, q=n, center=False, niter=6)
    Z = X @ V[:, :n]
    lo, hi = Z.quantile(0.01, dim=0), Z.quantile(0.99, dim=0)
    Z = ((Z - lo) / (hi - lo)).clamp(0, 1)
    out, k = [], 0
    for t in token_list:
        out.append(Z[k:k + t.shape[0]].reshape(grid, grid, n).numpy())
        k += t.shape[0]
    return out


# ---------------------------------------------------------------- environment record
def environment(device: str) -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        if platform.system() == "Darwin":
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        elif platform.system() == "Linux":
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    import timm, torchvision, einops  # noqa: F401
    gpu = None
    if device == "cuda":
        gpu = torch.cuda.get_device_name(0)
    elif device == "mps":
        gpu = "Apple GPU (MPS)"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "cpu_threads": torch.get_num_threads(),
        "device": device,
        "gpu": gpu,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
        "einops": einops.__version__,
        "numpy": np.__version__,
    }


def pick_device() -> str:
    # CPU by default: the model is small and CPU float32 keeps the numbers reproducible.
    return os.environ.get("LAB8_DEVICE", "cpu")


# ---------------------------------------------------------------- end-to-end run
def run(save=True, verbose=True) -> dict:
    t_all = time.perf_counter()
    device = pick_device()
    labels, pils, x = load_inputs()
    grid = IMG_SIZE // PATCH

    # control 1: pixel space
    pix = cosine_matrix(x)

    # pretrained
    t0 = time.perf_counter()
    enc, load_info = load_pretrained_encoder(device)
    t_load = time.perf_counter() - t0
    trace = {"input_to_encoder": [len(x), 3, 1, IMG_SIZE, IMG_SIZE]}
    hooks = [enc.patch_embed_img.register_forward_hook(
                 lambda m, i, o: trace.__setitem__("after_2D_patch_embedding", list(o.shape))),
             enc.blocks[0].register_forward_hook(
                 lambda m, i, o: trace.__setitem__("after_block_1", list((o[0] if isinstance(o, tuple) else o).shape)))]
    t0 = time.perf_counter()
    tok = extract_tokens(enc, x, device)
    t_inf = time.perf_counter() - t0
    for h in hooks:
        h.remove()
    trace.update({"encoder_output_tokens": list(tok.shape), "after_mean_pool": [tok.shape[0], tok.shape[2]],
                  "num_blocks": len(enc.blocks)})
    tok2 = extract_tokens(enc, x, device)            # determinism check (eval mode, no dropout)
    deterministic = bool(torch.equal(tok, tok2))
    emb = pool(tok)
    pre = cosine_matrix(emb)
    pca_maps = pca_rgb(list(tok), grid)
    del enc

    # control 2: random-init encoder, same architecture
    renc = random_init_encoder(device)
    rtok = extract_tokens(renc, x, device)
    rnd = cosine_matrix(pool(rtok))
    del renc

    rows = []
    for a, b in PAIRS:
        k = f"{a}-{b}"
        rows.append({"pair": k,
                     "relation": "same object, two views" if (a, b) == ("A", "B") else "different objects",
                     "pixel_cosine": pair_values(pix, labels)[k],
                     "random_init_vit_cosine": pair_values(rnd, labels)[k],
                     "vjepa21_pretrained_cosine": pair_values(pre, labels)[k]})
    spaces = {"pixel": pix, "random_init_vit": rnd, "vjepa21_pretrained": pre}
    margins = {k: margin(pair_values(M, labels)) for k, M in spaces.items()}
    ratios = {k: distance_ratio(pair_values(M, labels)) for k, M in spaces.items()}

    results = {
        "question": "Does the pretrained V-JEPA 2.1 representation place two views of the same "
                    "object closer together than a different object?",
        "model": {"family": MODEL_FAMILY, "architecture": ARCH, "hub_entry": HUB_ENTRY,
                  "checkpoint_url": CHECKPOINT_URL, "repo": REPO_URL,
                  "repo_commit_pinned": REPO_COMMIT, "repo_commit_used": repo_commit(),
                  **load_info},
        "preprocessing": {"resize_short_side": RESIZE_SIZE, "center_crop": IMG_SIZE,
                          "normalize_mean": IMAGENET_MEAN, "normalize_std": IMAGENET_STD,
                          "input_layout": "[N,3,1,384,384] -> 2D image tokenizer",
                          "patch": PATCH, "tokens_per_image": grid * grid},
        "inputs": [{"label": l, "file": f, "description": d,
                    "original_size": list(p.size)} for (l, f, d), p in zip(INPUTS, pils)],
        "feature_shapes": {"tokens": list(tok.shape), "pooled": list(emb.shape)},
        "shape_trace": trace,
        "eval_mode_deterministic": deterministic,
        "pooling": "mean over all 576 last-layer patch tokens (after final LayerNorm)",
        "similarity": "cosine",
        "table": rows,
        "margins_same_minus_max_different": margins,
        "distance_ratio_same_over_min_different": ratios,
        "matrices": {"labels": labels, "pixel": pix.tolist(), "random_init_vit": rnd.tolist(),
                     "vjepa21_pretrained": pre.tolist()},
        "runtime_s": {"load_model": round(t_load, 2), "inference_3_images": round(t_inf, 3),
                      "total": round(time.perf_counter() - t_all, 2)},
        "seed_random_init": SEED,
        "environment": environment(device),
    }

    if save:
        OUT_DIR.mkdir(exist_ok=True)
        FIG_DIR.mkdir(exist_ok=True)
        import pandas as pd
        pd.DataFrame(rows).to_csv(OUT_DIR / "similarity_table.csv", index=False, float_format="%.4f")
        with open(OUT_DIR / "results.json", "w") as f:
            json.dump(results, f, indent=2)
        np.savez(OUT_DIR / "pooled_embeddings.npz", labels=np.array(labels),
                 vjepa21_pretrained=emb.numpy(), random_init_vit=pool(rtok).numpy())
        make_figures(labels, pils, x, {"Pixel space": pix, "Random-init ViT-B (same arch)": rnd,
                                       "V-JEPA 2.1 ViT-B (pretrained)": pre}, pca_maps)
        (OUT_DIR / "observation.md").write_text(observation_text(results))
    if verbose:
        print_summary(results)
    results["_pca_maps"] = pca_maps  # for the notebook, not saved to JSON
    return results


# ---------------------------------------------------------------- figures & text
def make_figures(labels, pils, x, mats: dict, pca_maps):
    import matplotlib
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    desc = {l: d for l, _, d in INPUTS}
    # 1. inputs: original and the 384x384 crop the model sees
    fig, ax = plt.subplots(2, 3, figsize=(11, 7))
    for j, (l, p) in enumerate(zip(labels, pils)):
        ax[0, j].imshow(p); ax[0, j].set_title(f"{l}: {desc[l]}\noriginal {p.size[0]}x{p.size[1]}", fontsize=9)
        ax[1, j].imshow(denormalize(x[j])); ax[1, j].set_title(f"{l}: model input 384x384 (center crop)", fontsize=9)
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout(); fig.savefig(FIG_DIR / "inputs.png", dpi=120); plt.close(fig)

    # 2. similarity matrices
    fig, ax = plt.subplots(1, len(mats), figsize=(4.2 * len(mats), 4))
    for a, (name, M) in zip(ax, mats.items()):
        off = M[~np.eye(len(M), dtype=bool)]
        im = a.imshow(M, cmap="viridis", vmin=off.min() - 0.02, vmax=1.0)
        a.set_xticks(range(len(labels)), labels); a.set_yticks(range(len(labels)), labels)
        for i in range(len(M)):
            for j in range(len(M)):
                a.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                       color="white" if M[i, j] < (off.min() + 1) / 2 else "black", fontsize=10)
        a.set_title(name, fontsize=10)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle("Cosine similarity (A, B = two views of one motorcycle; C = cat)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG_DIR / "similarity_matrices.png", dpi=120); plt.close(fig)

    # 3. PCA of pretrained patch tokens
    fig, ax = plt.subplots(2, 3, figsize=(10, 6.8))
    for j, l in enumerate(labels):
        ax[0, j].imshow(denormalize(x[j])); ax[0, j].set_title(f"{l} input", fontsize=9)
        ax[1, j].imshow(pca_maps[j], interpolation="nearest")
        ax[1, j].set_title(f"{l}: top-3 PCA of 24x24 patch features", fontsize=9)
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout(); fig.savefig(FIG_DIR / "patch_feature_pca.png", dpi=120); plt.close(fig)


def observation_text(r: dict) -> str:
    t = {row["pair"]: row for row in r["table"]}
    m = r["margins_same_minus_max_different"]
    q = r["distance_ratio_same_over_min_different"]
    ab, ac, bc = (t[k]["vjepa21_pretrained_cosine"] for k in ("A-B", "A-C", "B-C"))
    closer = ab > max(ac, bc)
    lines = [
        "### Observation (generated from this run's numbers)",
        "",
        f"With the pretrained V-JEPA 2.1 ViT-B, the two motorcycle views have cosine similarity "
        f"**{ab:.3f}**, compared with **{ac:.3f}** (A-C) and **{bc:.3f}** (B-C) for motorcycle vs. cat. "
        + ("So in this tiny test, the representation **does** place the two views of the same object closer "
           "together than the different object." if closer else
           "So in this tiny test, the representation **does not** place the two views closer than the "
           "different object. This is an unexpected result and is reported as observed."),
        "",
        "| space | margin sim(A,B) - max(sim(A,C), sim(B,C)) | distance ratio (1-sim(A,B)) / (1-max(sim(A,C), sim(B,C))) |",
        "|---|---|---|",
        f"| raw pixels | {m['pixel']:+.3f} | {q['pixel']:.3f} |",
        f"| random-init ViT-B | {m['random_init_vit']:+.3f} | {q['random_init_vit']:.3f} |",
        f"| V-JEPA 2.1 ViT-B (pretrained) | {m['vjepa21_pretrained']:+.3f} | {q['vjepa21_pretrained']:.3f} |",
        "",
        "Raw cosines sit on different scales in each space: pixel cosines are spread out, while ViT cosines "
        "bunch near 1. The distance ratio is therefore used to compare spaces. A value below 1 means the "
        "same-object pair is closer, and **lower is better**.",
        "",
    ]
    others = {k: v for k, v in q.items() if k != "vjepa21_pretrained"}
    names = {"pixel": "raw pixels", "random_init_vit": "the random-init network"}
    nxt = min(others, key=others.get)
    p_, o_ = q["vjepa21_pretrained"], others[nxt]
    if p_ < 0.9 * o_:
        lines.append(f"The pretrained features give the lowest ratio ({p_:.3f}, vs. {q['pixel']:.3f} for pixels "
                     f"and {q['random_init_vit']:.3f} for the untrained network). Relative to how far apart the "
                     "motorcycle and the cat are, the learned representation pulls the two views closer than raw "
                     "pixels or the architecture alone. Pretraining therefore adds something beyond the network "
                     "design.")
    elif p_ <= 1.1 * o_:
        lines.append(f"The pretrained ratio ({p_:.3f}) is within 10% of {names[nxt]} ({o_:.3f}). With three "
                     "images this gap is too small to count as evidence that pretraining helps on this pair: "
                     "the easy, almost pixel-aligned stereo views are separated about as well without learned "
                     "weights.")
    else:
        lines.append(f"The pretrained features do **not** give the lowest ratio: {names[nxt]} "
                     f"{'do' if nxt == 'pixel' else 'does'} "
                     f"({o_:.3f} vs. {p_:.3f}). The two views come from a stereo pair and are almost pixel-aligned, "
                     "so this easy pair does not show an advantage for the learned representation. This is an "
                     "honest negative result for these three inputs.")
    return "\n".join(lines) + "\n"


def print_summary(r: dict):
    import pandas as pd
    print(f"\n{r['model']['family']} {r['model']['architecture']}")
    print(f"checkpoint: {r['model']['checkpoint_url']}  (key '{r['model']['checkpoint_key_used']}', "
          f"strict={r['model']['load_strict']}, sha256 {r['model']['checkpoint_sha256'][:16]}...)")
    print(f"tokens {r['feature_shapes']['tokens']} -> pooled {r['feature_shapes']['pooled']}; "
          f"deterministic={r['eval_mode_deterministic']}; device={r['environment']['device']}")
    print(pd.DataFrame(r["table"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("margins:", {k: round(v, 4) for k, v in r["margins_same_minus_max_different"].items()})
    print("distance ratios (lower = same object relatively closer):",
          {k: round(v, 4) for k, v in r["distance_ratio_same_over_min_different"].items()})
    print("runtime_s:", r["runtime_s"])


if __name__ == "__main__":
    run()
