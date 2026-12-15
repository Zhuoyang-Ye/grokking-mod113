"""Build the write-up page from results/data.json and page_template.html.

Writes two copies:
  results/index.html  - the page body, for viewing locally or embedding
  docs/index.html     - a standalone HTML document served by GitHub Pages

If runs/no_wd/log.json exists (after training the no-weight-decay control),
its curve is added to the data; otherwise any control data already saved in
results/data.json is kept.
"""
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
    json.dump(data, open("results/data.json", "w"), separators=(",", ":"))

body = open("page_template.html").read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
open("results/index.html", "w").write(body)

# Standalone document for GitHub Pages: head elements from the template go in <head>,
# everything from the first page block on goes in <body>.
split = body.index('<div class="wrap">')
desc = ("A one-layer transformer memorizes (a + b) mod 113, then generalizes thousands of epochs later. "
        "Reverse-engineering the Fourier algorithm it learns, with ablations and progress measures.")
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="{desc}">
<meta property="og:title" content="Grokking Mod 113">
<meta property="og:description" content="{desc}">
<meta property="og:type" content="article">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='-10 -10 20 20'%3E%3Ccircle r='8' fill='none' stroke='%232f5d8a' stroke-width='2'/%3E%3Cline x1='0' y1='0' x2='0' y2='-6' stroke='%23c2571f' stroke-width='2'/%3E%3C/svg%3E">
<style>:root{{color-scheme:light}} body{{margin:0}} img{{max-width:100%}} [hidden]{{display:none!important}}</style>
{body[:split].rstrip()}
</head>
<body>
{body[split:].strip()}
</body>
</html>
"""
os.makedirs("docs", exist_ok=True)
open("docs/index.html", "w").write(page)
open("docs/.nojekyll", "w").close()
print(f"results/index.html {len(body)//1024} KB | docs/index.html {len(page)//1024} KB | control included: {'control' in data}")
