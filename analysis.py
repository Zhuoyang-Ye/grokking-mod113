"""Reverse-engineer the trained model and compute progress measures over training.

Claim being tested (Nanda et al. 2023): the network computes (a+b) mod p by
  1. embedding a and b as cos/sin(w_k a), cos/sin(w_k b) for a few key frequencies w_k = 2*pi*k/p,
  2. using attention + MLP to form products, i.e. cos(w_k(a+b)), sin(w_k(a+b)) via trig identities,
  3. reading out logit(c) ~ sum_k cos(w_k(a+b-c)), which peaks exactly at c = (a+b) mod p.

Outputs go to results/: figures (PNG) and data.json for the write-up page.
"""
import glob, json, os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import OneLayerTransformer, make_data

RUN = os.environ.get("RUN", "runs/main")
OUT = os.environ.get("OUT", "results")
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)

cfg = json.load(open(f"{RUN}/log.json"))["config"]
p = cfg["p"]
tokens, labels, tr, te = make_data(p, cfg["frac_train"], cfg["seed"])


# ---------- Fourier basis over Z_p ----------
def fourier_basis(p):
    """Rows: constant, then cos(w_k x), sin(w_k x) for k = 1..(p-1)/2. Orthonormal."""
    x = np.arange(p)
    rows, names = [np.ones(p)], ["const"]
    for k in range(1, p // 2 + 1):
        rows += [np.cos(2 * np.pi * k * x / p), np.sin(2 * np.pi * k * x / p)]
        names += [f"cos {k}", f"sin {k}"]
    B = np.stack(rows)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    return B, names


FB, fnames = fourier_basis(p)
n_freq = p // 2


def load(path):
    m = OneLayerTransformer(p=p)
    m.load_state_dict(torch.load(path))
    m.eval()
    return m


def run_all(m):
    cache = {}
    logits = m(tokens, cache)
    return logits.double(), cache


def embed_freq_norms(m):
    """Norm of the token embedding along each frequency (cos and sin combined)."""
    WE = m.W_E[:, :p].numpy()  # [d_model, p]
    coef = WE @ FB.T  # [d_model, p]: projection on each Fourier row
    sq = (coef ** 2).sum(0)
    per_k = np.array([sq[2 * k - 1] + sq[2 * k] for k in range(1, n_freq + 1)])
    return np.sqrt(per_k), sq[0]


def neuron_freq_fraction(post):
    """For each neuron, fraction of its (centered) variance over the (a,b) grid
    explained by each frequency k (terms involving only frequency k in a and/or b)."""
    acts = post.numpy().reshape(p, p, -1)  # [a, b, neuron]
    acts = acts - acts.mean((0, 1), keepdims=True)
    coef = np.einsum("ia,jb,abn->ijn", FB, FB, acts, optimize=True)  # 2D Fourier coefficients
    total = (coef ** 2).sum((0, 1)) + 1e-12
    frac = np.zeros((n_freq, acts.shape[-1]))
    for k in range(1, n_freq + 1):
        idx = [0, 2 * k - 1, 2 * k]
        frac[k - 1] = (coef[np.ix_(idx, idx)] ** 2).sum((0, 1)) / total
    return frac  # [freq, neuron]


def trig_directions(freqs):
    """cos(w_k(a+b-c)) and sin(w_k(a+b-c)) as [p*p, p] arrays, normalized."""
    a = tokens[:, 0].numpy()[:, None]
    b = tokens[:, 1].numpy()[:, None]
    c = np.arange(p)[None, :]
    dirs = []
    for k in freqs:
        ang = 2 * np.pi * k * (a + b - c) / p
        for d in (np.cos(ang), np.sin(ang)):
            dirs.append(d / np.linalg.norm(d))
    return dirs


def restricted_excluded(logits, dirs):
    """Project logits onto the key-frequency trig directions.
    restricted = only those components (+ per-input mean); excluded = everything else."""
    L = logits.numpy()
    mean = L.mean(1, keepdims=True)
    Lc = L - mean
    proj = sum((Lc * d).sum() * d for d in dirs)
    return torch.tensor(proj + mean), torch.tensor(L - proj)


def ce(logits, idx):
    return F.cross_entropy(logits[idx], labels[idx]).item()


# ================= Final model analysis =================
final = load(f"{RUN}/final.pt")
logits, cache = run_all(final)
print(f"final: train loss {ce(logits, tr):.2e}, test loss {ce(logits, te):.2e}, "
      f"test acc {(logits[te].argmax(-1) == labels[te]).float().mean():.4f}")

# 1) Key frequencies from the MLP neurons
post = cache["mlp_post"]
frac = neuron_freq_fraction(post)
alive = post.numpy().std(0) > 1e-3  # neurons that ever vary
best_k = frac.argmax(0) + 1
best_frac = frac.max(0)
clustered = alive & (best_frac > 0.85)
counts = np.bincount(best_k[clustered], minlength=n_freq + 1)
key_freqs = [int(k) for k in np.argsort(-counts) if counts[k] >= 5]
key_freqs = sorted(key_freqs)
if not key_freqs:  # untrained / not-yet-grokked model: fall back to top embedding frequencies
    key_freqs = sorted(int(k) + 1 for k in np.argsort(-embed_freq_norms(final)[0])[:5])
    print("WARNING: no neuron clusters found; using top-5 embedding frequencies", key_freqs)
print("key frequencies:", key_freqs, "neurons per freq:", [int(counts[k]) for k in key_freqs])
print(f"alive neurons: {alive.sum()}, of which {clustered.sum()} have >85% variance on one frequency")

# 2) Embedding Fourier spectrum
enorm, const_norm = embed_freq_norms(final)
emb_key_share = (enorm[np.array(key_freqs) - 1] ** 2).sum() / (enorm ** 2).sum()
print(f"embedding: {emb_key_share:.1%} of (non-constant) squared norm on key freqs")

# 3) Logits: how much is explained by sum_k cos/sin(w_k(a+b-c))?
dirs = trig_directions(key_freqs)
restr, excl = restricted_excluded(logits, dirs)
Lc = logits.numpy() - logits.numpy().mean(1, keepdims=True)
ev = 1 - ((Lc - (restr.numpy() - logits.numpy().mean(1, keepdims=True))) ** 2).sum() / (Lc ** 2).sum()
print(f"logits: {ev:.1%} of centered logit variance explained by {2*len(key_freqs)} trig directions")
print(f"restricted loss (all data) {ce(restr, torch.arange(p*p)):.2e}, "
      f"excluded loss (train) {ce(excl, tr):.2e}")

# 4) Ablation: zero out the key-frequency directions in the embedding
WE = final.W_E.data.clone()
coef = WE[:, :p].numpy() @ FB.T
for k in key_freqs:
    coef[:, 2 * k - 1] = 0
    coef[:, 2 * k] = 0
abl = load(f"{RUN}/final.pt")
abl.W_E.data[:, :p] = torch.tensor(coef @ FB, dtype=WE.dtype)
abl_logits, _ = run_all(abl)
abl_acc = (abl_logits[te].argmax(-1) == labels[te]).float().mean().item()
# control: remove the same number of random non-key frequencies
rng = np.random.default_rng(0)
nonkey = [k for k in range(1, n_freq + 1) if k not in key_freqs]
ctrl_accs = []
for _ in range(10):
    ks = rng.choice(nonkey, len(key_freqs), replace=False)
    c2 = WE[:, :p].numpy() @ FB.T
    for k in ks:
        c2[:, 2 * k - 1] = 0
        c2[:, 2 * k] = 0
    m2 = load(f"{RUN}/final.pt")
    m2.W_E.data[:, :p] = torch.tensor(c2 @ FB, dtype=WE.dtype)
    l2, _ = run_all(m2)
    ctrl_accs.append((l2[te].argmax(-1) == labels[te]).float().mean().item())
print(f"ablate key freqs in embedding -> test acc {abl_acc:.4f}; "
      f"ablate {len(key_freqs)} random other freqs -> {np.mean(ctrl_accs):.4f} ± {np.std(ctrl_accs):.4f}")

# ================= Progress measures over training =================
log = json.load(open(f"{RUN}/log.json"))["log"]
ckpts = sorted(glob.glob(f"{RUN}/ckpts/*.pt"))
prog = []
for path in ckpts:
    ep = int(os.path.basename(path)[:-3])
    m = load(path)
    lg, _ = run_all(m)
    r, e = restricted_excluded(lg, dirs)
    en, _ = embed_freq_norms(m)
    prog.append(dict(
        epoch=ep,
        train_loss=ce(lg, tr), test_loss=ce(lg, te),
        restricted_loss=ce(r, torch.arange(p * p)),
        excluded_loss=ce(e, tr),
        emb_key_share=float((en[np.array(key_freqs) - 1] ** 2).sum() / (en ** 2).sum()),
        weight_sq=float(sum((q ** 2).sum() for q in m.parameters())),
    ))
print(f"computed progress measures on {len(prog)} checkpoints")


def first_epoch(series, cond):
    for r in series:
        if cond(r):
            return r["epoch"]
    return None


t_mem = first_epoch(log, lambda r: r["train_acc"] > 0.99)
t_grok = first_epoch(log, lambda r: r["test_acc"] > 0.99)
print(f"train acc >99% at epoch {t_mem}; test acc >99% at epoch {t_grok}")

# ================= Figures =================
ep = [r["epoch"] for r in log]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(ep, [r["train_loss"] for r in log], label="train")
ax[0].plot(ep, [r["test_loss"] for r in log], label="test")
ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
ax[1].plot(ep, [r["train_acc"] for r in log], label="train")
ax[1].plot(ep, [r["test_acc"] for r in log], label="test")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/curves.png", dpi=130); plt.close()

plt.figure(figsize=(10, 3))
plt.bar(range(1, n_freq + 1), enorm)
plt.xlabel("frequency k"); plt.ylabel("embedding norm"); plt.title("Token embedding in the Fourier basis")
plt.tight_layout(); plt.savefig(f"{OUT}/embed_fourier.png", dpi=130); plt.close()

pe = [r["epoch"] for r in prog]
plt.figure(figsize=(8, 4))
for key, lab in [("train_loss", "train"), ("test_loss", "test"),
                 ("restricted_loss", "restricted (key freqs only)"), ("excluded_loss", "excluded (key freqs removed, train)")]:
    plt.plot(pe, [r[key] for r in prog], label=lab)
plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/progress.png", dpi=130); plt.close()

# example neurons: top neuron per key frequency
examples = []
acts = post.numpy().reshape(p, p, -1)
for k in key_freqs:
    cand = np.where(clustered & (best_k == k))[0]
    if len(cand) == 0:
        cand = np.array([int(np.argmax(frac[k - 1]))])
    n = int(cand[np.argmax(acts[:, :, cand].std((0, 1)))])
    examples.append((k, n))
fig, ax = plt.subplots(1, len(examples), figsize=(3.2 * len(examples), 3))
for a_, (k, n) in zip(np.atleast_1d(ax), examples):
    a_.imshow(acts[:, :, n], cmap="RdBu_r", origin="lower")
    a_.set_title(f"neuron {n} (freq {k})"); a_.set_xlabel("b"); a_.set_ylabel("a")
plt.tight_layout(); plt.savefig(f"{OUT}/neurons.png", dpi=130); plt.close()

# ================= Data for the write-up page =================
def r3(x):
    return float(f"{x:.4g}")

data = dict(
    p=p, frac_train=cfg["frac_train"], wd=cfg["wd"], lr=cfg["lr"], epochs=cfg["epochs"],
    t_mem=t_mem, t_grok=t_grok,
    curves=[dict(epoch=r["epoch"], train_loss=r3(r["train_loss"]), test_loss=r3(r["test_loss"]),
                 train_acc=r3(r["train_acc"]), test_acc=r3(r["test_acc"]), weight_norm=r3(r["weight_norm"]))
            for r in log[::2]],
    progress=[{k: (r3(v) if isinstance(v, float) else v) for k, v in r.items()} for r in prog],
    embed_norms=[r3(x) for x in enorm],
    key_freqs=key_freqs,
    neurons_per_freq=[int(counts[k]) for k in key_freqs],
    n_alive=int(alive.sum()), n_clustered=int(clustered.sum()),
    emb_key_share=r3(emb_key_share), logit_ev=r3(ev),
    restricted_loss=r3(ce(restr, torch.arange(p * p))), full_loss=r3(ce(logits, torch.arange(p * p))),
    chance_loss=r3(float(np.log(p))),
    ablate_key_acc=r3(abl_acc), ablate_rand_acc=r3(float(np.mean(ctrl_accs))), ablate_rand_std=r3(float(np.std(ctrl_accs))),
    final_test_acc=r3((logits[te].argmax(-1) == labels[te]).float().mean().item()),
    neurons=[dict(freq=k, idx=n, acts=np.round(acts[:, :, n] / np.abs(acts[:, :, n]).max(), 2).tolist())
             for k, n in examples],
)
json.dump(data, open(f"{OUT}/data.json", "w"))
print("wrote", f"{OUT}/data.json", os.path.getsize(f"{OUT}/data.json") // 1024, "KB")
