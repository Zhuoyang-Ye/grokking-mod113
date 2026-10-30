"""Train the 1-layer transformer on (a + b) mod p with full-batch AdamW.

Hyperparameters follow Nanda et al. (2023): 30% of all pairs as training data,
lr 1e-3, weight decay 1.0, betas (0.9, 0.98). Weight decay is what drives the
model from memorization to the generalizing algorithm.
"""
import argparse, json, os, time
import torch
import torch.nn.functional as F
from model import OneLayerTransformer, make_data


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def loss_and_acc(model, tokens, labels):
    logits = model(tokens)
    # float64 loss keeps tiny losses (~1e-7) precise; MPS has no float64, so use float32 there
    logits = logits.float() if logits.device.type == "mps" else logits.double()
    loss = F.cross_entropy(logits, labels)
    acc = (logits.argmax(-1) == labels).float().mean()
    return loss, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--frac_train", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=25000)
    ap.add_argument("--ckpt_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(f"{args.out}/ckpts", exist_ok=True)
    tokens, labels, tr, te = make_data(args.p, args.frac_train, args.seed)
    dev = pick_device(args.device)
    print(f"device: {dev}", flush=True)
    model = OneLayerTransformer(p=args.p)  # init on CPU so every device starts from identical weights
    model.to(dev)
    tokens, labels, tr, te = tokens.to(dev), labels.to(dev), tr.to(dev), te.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(s / 10, 1))

    log = []
    t0 = time.time()
    for epoch in range(args.epochs + 1):
        train_loss, train_acc = loss_and_acc(model, tokens[tr], labels[tr])
        if epoch % 50 == 0:
            with torch.no_grad():
                test_loss, test_acc = loss_and_acc(model, tokens[te], labels[te])
                wnorm = sum((p_ ** 2).sum() for p_ in model.parameters()).sqrt()
            log.append(dict(epoch=epoch, train_loss=train_loss.item(), test_loss=test_loss.item(),
                            train_acc=train_acc.item(), test_acc=test_acc.item(), weight_norm=wnorm.item()))
        if epoch % args.ckpt_every == 0:
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f"{args.out}/ckpts/{epoch:06d}.pt")
        if epoch % 1000 == 0:
            r = log[-1]
            print(f"ep {epoch:6d} | train {r['train_loss']:.2e} ({r['train_acc']:.3f}) | "
                  f"test {r['test_loss']:.2e} ({r['test_acc']:.3f}) | |w| {r['weight_norm']:.1f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
            with open(f"{args.out}/log.json", "w") as f:
                json.dump(dict(config=vars(args), log=log), f)
        if epoch == args.epochs:
            break
        opt.zero_grad()
        train_loss.backward()
        opt.step()
        sched.step()

    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f"{args.out}/final.pt")
    with open(f"{args.out}/log.json", "w") as f:
        json.dump(dict(config=vars(args), log=log), f)


if __name__ == "__main__":
    main()
