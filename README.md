# Lab Assignment 8: A Minimal World Model Project
**V-JEPA 2.1 (distilled ViT-B/16) frozen-feature image similarity**, Ariful Haque, CCIS 727

This project runs the smallest official V-JEPA 2.1 checkpoint on three openly licensed images: two camera views of one motorcycle (A, B) and a cat (C). It uses frozen weights in inference mode and compares the cosine similarity of mean-pooled features. Two controls use the same pipeline: raw pixels, and the same architecture with random weights. Nothing is trained or fine-tuned.

## Contents
| File | Purpose |
|---|---|
| `Lab8_VJEPA21_Similarity.ipynb` | **Main deliverable, with saved outputs.** Covers the five steps, the tables, the figures, the observation and the limitation. |
| `vjepa21_similarity.py` | All code: model loading, preprocessing, features, controls, figures and the auto-generated observation. Runs standalone with `python vjepa21_similarity.py`. |
| `setup_env.sh`, `requirements.txt` | Creates `.venv` and clones the official repo at the pinned commit into `external/vjepa2` (git-ignored). |
| `inputs/` | The three input images and `SOURCES.md` (licences). |
| `outputs/results.json` | Model, checkpoint SHA-256, load report, preprocessing, shapes, matrices, margins, runtimes and environment. |
| `outputs/similarity_table.csv`, `outputs/observation.md`, `outputs/pooled_embeddings.npz`, `outputs/figures/*.png` | Result table, generated observation, 768-d vectors and figures. |
| `make_submission_zip.sh` | Builds the Canvas ZIP after the notebook has been run. |

## Setup and run (macOS or Linux, CPU is enough)
```bash
cd Assignment8
bash setup_env.sh                       # .venv + pip install + clone facebookresearch/vjepa2 @ 204698b4
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace Lab8_VJEPA21_Similarity.ipynb   # or open it in Jupyter and Run All
bash make_submission_zip.sh             # -> Lab8_Ariful_Haque_VJEPA21.zip
```
- The first run downloads the official checkpoint into `~/.cache/torch/hub/checkpoints/`, outside this folder. Weights are never committed or uploaded. Its size and SHA-256 are recorded in `outputs/results.json`.
- The notebook runs on CPU by default for reproducibility. Use `LAB8_DEVICE=mps` (Apple GPU) or `cuda` to change this. To use a checkpoint stored elsewhere, set `VJEPA21_CKPT=/path/file.pt`. To use an existing clone of the repo, set `VJEPA2_REPO=/path/vjepa2`.
- The run is deterministic: eval mode, no dropout, and every forward pass is computed twice and checked for equality. The random-init control uses seed 0.

## The five steps (short notes; full version in the notebook)
**1. Question.** Does the pretrained V-JEPA 2.1 representation place two views of the same object closer together than a different object?

**2. Model.** V-JEPA 2.1, ViT-B/16, listed as 80M parameters in the repo (the encoder loaded here has 86.8M; the 22.9M-parameter predictor is built but unused), 384 px, distilled from the V-JEPA 2.1 ViT-G teacher. Checkpoint `vjepa2_1_vitb_dist_vitG_384.pt` from https://dl.fbaipublicfiles.com/vjepa2/, as listed in the README of https://github.com/facebookresearch/vjepa2 (commit `204698b4`). The `ema_encoder` weights are loaded with `strict=True` into the repo's own `vjepa2_1_vit_base_384` architecture. Preprocessing follows the repo's image-eval transform: resize to 438, center-crop 384, ImageNet mean/std. Images enter as `[N,3,1,384,384]`, which selects the 2D image tokenizer, as in the paper. The CPU/GPU used is recorded in `outputs/results.json → environment`.
*Changes from the repo's example:* at this commit the repo's hub file points its download URL at `localhost:8300`, a testing setting. The architecture is therefore built with `pretrained=False`, and the official checkpoint is loaded manually. The predictor that the hub function builds is discarded.

**3. Tiny example.** There are three inputs and three pairwise cosines (A–B, A–C, B–C) in three spaces: pixels, random-init ViT-B and pretrained V-JEPA 2.1. Across spaces I compare the *distance ratio* (1 − cos(A,B)) / (1 − max(cos(A,C), cos(B,C))), because untrained ViTs pack all cosines near 1. There is also a PCA view of the 576 patch features per image.

**4. Flow.**
`image → resize/crop/normalize → 2D patch embedding (16×16 conv, 576 tokens) + image-modality embedding → ViT-B encoder (12 blocks, RoPE attention) → final LayerNorm → patch features 576×768 → mean-pool → 768-d → cosine similarity`.
*Used here:* tokenizer, encoder and pooling. *Pretraining only:* block masking; the **predictor**, which takes context tokens plus positional mask tokens and predicts the masked tokens' *representations*; the frozen ViT-G **teacher** (targets) and the EMA copy of the student; and the L1 loss in representation space, including V-JEPA 2.1's context loss on visible tokens. I-JEPA and V-JEPA predict **embeddings** of hidden regions, not pixels. MAE-style methods reconstruct pixels through a decoder. Predicting in feature space lets the model ignore unpredictable pixel detail. In the I-JEPA paper, Table 7 shows that switching the target to pixels drops 1% ImageNet accuracy from 66.9% to 40.7%.

**5. Observation and limitation.** Submitted run: Apple M5 Max, CPU, torch 2.15.0. The model loaded in 35.9 s and inference on 3 images took 0.31 s.

| pair | pixels | random-init ViT-B | V-JEPA 2.1 pretrained |
|---|---|---|---|
| A–B (same motorcycle, two views) | 0.431 | 0.985 | **0.999** |
| A–C (motorcycle vs. cat) | 0.116 | 0.708 | 0.841 |
| B–C (motorcycle vs. cat) | 0.099 | 0.719 | 0.838 |
| distance ratio (lower = better) | 0.644 | 0.054 | **0.009** |

*Observation:* yes. The pretrained representation places the two views far closer together than either view is to the cat. Its distance ratio (0.009) is about 6× lower than the untrained network with the same architecture (0.054) and about 70× lower than raw pixels (0.644), so the effect comes from pretraining and not only from the architecture. The patch-feature PCA (`outputs/figures/patch_feature_pca.png`) shows matching structure in A and B, with the motorcycle body, the floor and the background shelving in consistent colours. The cat maps to different components. Full generated text: `outputs/observation.md`. *Limitation:* this is three images, not a benchmark. The positive pair is a stereo pair with a small baseline, so it is easy, and pixels alone already rate it as similar. Mean pooling also includes the shared garage background. Cosine similarity shows that features are close. It does not show object identity, 3D understanding or physics. This demo uses only the encoder, so it supports a claim about the learned **representation**. It shows no **prediction** (the predictor is unused) and no **generation** (nothing is decoded into pixels or video).

## Sources and attribution
- Official code (MIT): https://github.com/facebookresearch/vjepa2 at commit `204698b45b3712590f06245fbfba32d3be539812`. The model definition is used unmodified. The image transform mirrors `evals/image_classification_frozen/eval.py`, and the key cleaning mirrors `src/hub/backbones.py`.
- Mur-Labadia et al., *V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning*, arXiv:2603.14482 (2026).
- Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*, CVPR 2023, arXiv:2301.08243.
- Images: scikit-image sample data. The Middlebury 2014 stereo pair is by Scharstein et al., GCPR 2014. Chelsea the cat is CC0. See `inputs/SOURCES.md`.
- `vjepa21_similarity.py` and the notebook are my own code. They call the official repo for the network.
