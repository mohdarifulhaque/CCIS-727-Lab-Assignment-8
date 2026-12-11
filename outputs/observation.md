### Observation (generated from this run's numbers)

With the pretrained V-JEPA 2.1 ViT-B, the two motorcycle views have cosine similarity **0.999**, compared with **0.841** (A-C) and **0.838** (B-C) for motorcycle vs. cat. So in this tiny test, the representation **does** place the two views of the same object closer together than the different object.

| space | margin sim(A,B) - max(sim(A,C), sim(B,C)) | distance ratio (1-sim(A,B)) / (1-max(sim(A,C), sim(B,C))) |
|---|---|---|
| raw pixels | +0.314 | 0.644 |
| random-init ViT-B | +0.265 | 0.054 |
| V-JEPA 2.1 ViT-B (pretrained) | +0.157 | 0.009 |

Raw cosines sit on different scales in each space: pixel cosines are spread out, while ViT cosines bunch near 1. The distance ratio is therefore used to compare spaces. A value below 1 means the same-object pair is closer, and **lower is better**.

The pretrained features give the lowest ratio (0.009, vs. 0.644 for pixels and 0.054 for the untrained network). Relative to how far apart the motorcycle and the cat are, the learned representation pulls the two views closer than raw pixels or the architecture alone. Pretraining therefore adds something beyond the network design.
