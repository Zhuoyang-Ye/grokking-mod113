"""Inline results/data.json (plus the no-weight-decay control, if present) into
page_template.html -> results/index.html."""
import json, os

data = json.load(open("results/data.json"))
ctrl_path = "runs/no_wd/log.json"
if os.path.exists(ctrl_path):
    L = json.load(open(ctrl_path))["log"]
    data["control"] = dict(
        curves=[dict(epoch=r["epoch"], test_acc=round(r["test_acc"], 4), test_loss=float(f"{r['test_loss']:.4g}"),
                     weight_norm=round(r["weight_norm"], 2)) for r in L[::2]],
        final_test_acc=L[-1]["test_acc"], final_epoch=L[-1]["epoch"],
        final_weight_norm=L[-1]["weight_norm"], best_test_acc=max(r["test_acc"] for r in L),
    )
html = open("page_template.html").read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
open("results/index.html", "w").write(html)
print("results/index.html", len(html) // 1024, "KB", "| control included:", "control" in data)
