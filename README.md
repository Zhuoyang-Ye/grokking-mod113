# Grokking Mod 113

A from-scratch replication of Nanda et al. (2023), *Progress measures for grokking via
mechanistic interpretability*. A one-layer transformer is trained on `(a + b) mod 113`
with 30% of pairs as training data. It memorizes quickly, generalizes much later
("grokking"), and the learned algorithm is reverse-engineered as Fourier-feature
addition on a circle.

**Interactive write-up: [zhuoyang-ye.github.io/grokking-mod113](https://zhuoyang-ye.github.io/grokking-mod113/)**

This is entry 01 of [Toy Model Zoo](https://zhuoyang-ye.github.io/toy-model-zoo/), a series of small networks reverse-engineered end to end ([code](https://github.com/Zhuoyang-Ye/toy-model-zoo)).

![Training curves](results/curves.png)

## Results

| | |
|---|---|
| Train accuracy > 99% | epoch 150 |
| Test accuracy > 99% | epoch 6,700 |
| Key frequencies (found from MLP neurons) | 3, 15, 16, 44, 49 |
| Embedding energy on key frequencies | 97.4% |
| MLP neurons with > 85% variance on one key frequency | 407 / 512 |
| Logit variance explained by `cos/sin(w_k(a+b−c))`, 10 directions | 98.6% |
| Test accuracy after removing key frequencies from the embedding | 0.9% (chance) |
| Test accuracy after removing 5 random other frequencies | 100% |
| Control without weight decay, test accuracy at epoch 10,000 | 19.7% |

**Progress measures.** Restricted loss (only the key-frequency part of the logits) falls
steadily during the apparent plateau, and excluded loss (that part removed, on training
data) rises. The circuit forms gradually before test accuracy jumps.

![Progress measures](results/progress.png)

**Neurons.** Each MLP neuron's activation over all 113 × 113 inputs is periodic in a
single key frequency.

![Example neurons](results/neurons.png)

The interactive write-up is published with GitHub Pages from `docs/` at
https://zhuoyang-ye.github.io/grokking-mod113/. Rebuild it with `python build_page.py`.

## Files

| File | What it does |
|---|---|
| `model.py` | 1-layer transformer (no LayerNorm) written directly in PyTorch, plus the dataset |
| `train.py` | Full-batch AdamW training with checkpoints every 250 epochs; runs on CPU, CUDA or Apple MPS |
| `analysis.py` | Fourier analysis of embeddings and neurons, logit decomposition, ablations, progress measures |
| `build_page.py` | Inlines `results/data.json` into `page_template.html` → `results/index.html` and the GitHub Pages copy `docs/index.html` |
| `bench.py` | Times training steps on each available device (CPU / MPS / CUDA) |

## Run

```bash
pip install -r requirements.txt
python train.py --epochs 10000 --out runs/main     # ~12 min on 2 CPU cores
python analysis.py                                  # figures + data in results/
python build_page.py                                # interactive write-up
```

Control without weight decay:

```bash
python train.py --epochs 10000 --wd 0 --out runs/no_wd
```

### GPU

`train.py` picks a device automatically (`--device auto`: CUDA, then Apple MPS, then CPU).
Force one with `--device cpu|mps|cuda`. Weights are initialized on CPU, so every device
starts from the same model. MPS has no float64, so the loss is computed in float32 there;
very small losses (~1e-7) are slightly noisier and the grokking epoch can shift a little.

```bash
python bench.py                                     # ms/step on each available device
python train.py --epochs 10000 --device mps --out runs/mps
RUN=runs/mps OUT=results_mps python analysis.py
```

The model is small (~226k parameters, 3 tokens), so per-step kernel overhead dominates
and a GPU gives limited speedup at this size. It helps more with larger models or many
runs at once.

## What the analysis checks

1. **Embedding**: project token embeddings onto a Fourier basis over Z_113; energy concentrates on a few key frequencies.
2. **Neurons**: 2-D Fourier transform of each MLP neuron's activation over all (a, b); most neurons sit on one key frequency.
3. **Logits**: fraction of logit variance explained by `cos/sin(w_k(a+b−c))` for the key frequencies.
4. **Ablation**: remove key frequencies from the embedding (vs. random other frequencies as a control).
5. **Progress measures**: restricted loss (only key-frequency logit components) and excluded loss (those components removed, on train data) across all checkpoints.

## Notes

- Only the final ("=") position is computed. This is exact: it is the only position read out, and with causal attention it sees every token.
- Restricted *accuracy* is not reported because any positive combination of `cos(w(a+b−c))` peaks at the correct answer by construction, so it is trivially high even for an untrained model. Restricted *loss* is the informative quantity.
- Key frequencies depend on the random seed.
- Training was stopped at 10,000 epochs (the paper ran 40,000) because losses and weight norm had flattened.

## Reference

Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). Progress measures
for grokking via mechanistic interpretability. *ICLR 2023*.
Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). Grokking:
Generalization beyond overfitting on small algorithmic datasets.
