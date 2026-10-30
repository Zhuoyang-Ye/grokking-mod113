"""Time full-batch training steps on each available device.

Usage:  python bench.py            (CPU, plus MPS/CUDA if available)
Prints ms per step and the projected time for a 10,000-epoch run.
"""
import time
import torch
import torch.nn.functional as F
from model import OneLayerTransformer, make_data

STEPS, WARMUP = 200, 20


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def bench(dev):
    torch.manual_seed(0)
    tokens, labels, tr, _ = make_data()
    x, y = tokens[tr].to(dev), labels[tr].to(dev)
    model = OneLayerTransformer().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
    for i in range(WARMUP + STEPS):
        if i == WARMUP:
            sync(dev); t0 = time.perf_counter()
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    sync(dev)
    return (time.perf_counter() - t0) / STEPS


devices = [torch.device("cpu")]
if torch.backends.mps.is_available():
    devices.append(torch.device("mps"))
if torch.cuda.is_available():
    devices.append(torch.device("cuda"))

print(f"torch {torch.__version__} | CPU threads {torch.get_num_threads()}")
base = None
for dev in devices:
    s = bench(dev)
    base = base or s
    print(f"{dev.type:>4}: {s*1000:6.2f} ms/step | 10k epochs ≈ {s*10000/60:4.1f} min | {base/s:4.2f}x vs CPU")
print("(cloud run for reference: ~56 ms/step on 2 CPU cores, ~12 min for 10k epochs incl. evaluation)")
