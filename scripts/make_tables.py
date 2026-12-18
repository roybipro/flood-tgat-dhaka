"""Turn finished runs into LaTeX tables, macros and a map for the paper.

    python scripts/make_tables.py --data data/processed/dhaka --runs runs --out paper_results

Writes stats.tex, forecast_table.tex, access_table.tex and access_map.pdf. Copy the folder into the
paper's results/ directory on Overleaf.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodnet.accessibility import nearest_hospital  # noqa: E402
from floodnet.dataset import Bundle  # noqa: E402
from floodnet.simulate import pregnolato_speed_factor  # noqa: E402

NAMES = {"persistence": "Persistence", "edgebank": "EdgeBank", "edgebank_rain": "EdgeBank+rain", "mlp": "MLP (no graph)",
         "sage": "GraphSAGE (static)", "tgat": "TGAT", "tgat_sage": "TGAT+GraphSAGE (ours)", "normal": "Normal network", "truth": "True flooded network"}
ORDER = ["persistence", "edgebank", "edgebank_rain", "mlp", "sage", "tgat", "tgat_sage"]

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--runs", default="runs")
ap.add_argument("--out", default="paper_results")
args = ap.parse_args()
b = Bundle(args.data)
name = b.meta["name"]
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
times = pd.read_csv(Path(args.data) / "times.csv", parse_dates=["time"]).time


def fmt(x, nd=3):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


# ---------------------------------------------------------------- dataset macros
ev = b.events
tr, va = b.splits["train"][1], b.splits["val"][1]
macros = {
    "nNodes": f"{b.n_nodes:,}", "nSegs": f"{b.n_edges:,}", "nHosp": f"{len(b.hosp):,}",
    "nEvents": f"{len(ev):,}", "nFloodEvents": f"{int((ev.kind == 1).sum()):,}",
    "nSegsEverFlooded": f"{ev[ev.kind == 1].eid.nunique():,}",
    "pctSegsEverFlooded": f"{100 * ev[ev.kind == 1].eid.nunique() / b.n_edges:.1f}",
    "nHours": f"{b.T:,}", "nScen": f"{len(b.scen_t)}",
    "periodStart": times.iloc[0].strftime("%Y"), "periodEnd": times.iloc[-1].strftime("%Y"),
    "trainEnd": times.iloc[tr - 1].strftime("%Y"), "valEnd": times.iloc[va - 1].strftime("%Y"),
    "horizon": str(b.h), "accessMin": str(b.meta["config"].get("access", {}).get("threshold_min", 15)),
}
cal = b.meta.get("calibration") or {}
macros["calibDrain"] = f"{cal.get('drain_mm_per_h', b.meta['config']['simulation']['drain_mm_per_h']):.1f}"
macros["calibShare"] = f"{100 * cal.get('target', 0.03):.0f}"
macros["calibScale"] = f"{cal.get('rain_scale', 1.0):.2f}"
mh = cal.get("median_flood_hours")
macros["floodMedianHours"] = "--" if mh is None else f"{mh:.0f}"
ph = cal.get("p90_flood_hours")
macros["floodPninetyHours"] = "--" if ph is None else f"{ph:.0f}"
(out / "stats.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))

# ---------------------------------------------------------------- forecasting table
rows = []
for f in glob.glob(f"{args.runs}/{name}/*_seed*.json"):
    r = json.load(open(f))
    rows.append({"model": r["model"], "seed": r["hparams"]["seed"], **r["test"]})
df = pd.DataFrame(rows)
cols = [("onset_ap", "Onset AP"), ("onset_auroc", "Onset AUROC"), ("recession_auroc", "Recess. AUROC"),
        ("ap", "AP (all)"), ("f1", "F1")]
agg = df.groupby("model")[[c for c, _ in cols]].agg(["mean", "std"])
best = {c: agg[(c, "mean")].max() for c, _ in cols}
lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
         "Model & " + " & ".join(h for _, h in cols) + " \\\\", "\\midrule"]
for m in [m for m in ORDER if m in agg.index]:
    cells = []
    for c, _ in cols:
        mu, sd = agg.loc[m, (c, "mean")], agg.loc[m, (c, "std")]
        s = fmt(mu) + ("" if not np.isfinite(sd) or df[df.model == m].seed.nunique() < 2 else f"$\\pm${sd:.3f}")
        cells.append(f"\\textbf{{{s}}}" if np.isfinite(mu) and abs(mu - best[c]) < 1e-9 else s)
    lines.append(NAMES[m] + " & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
(out / "forecast_table.tex").write_text("\n".join(lines) + "\n")
nseeds = int(df.groupby("model").seed.nunique().max())
onset_pos = int(df.onset_n_pos.iloc[0])
(out / "stats.tex").open("a").write(f"\\newcommand{{\\nSeeds}}{{{nseeds}}}\n\\newcommand{{\\nOnsetPos}}{{{onset_pos:,}}}\n"
                                     f"\\newcommand{{\\nTestQueries}}{{{int(df.n.iloc[0]):,}}}\n")

# ---------------------------------------------------------------- accessibility table
acc = pd.read_csv(f"{args.runs}/{name}/accessibility_summary.csv", index_col=0)
acols = [("pop_within_threshold", "Within thr."), ("pop_cut_off", "Cut off"), ("false_safe", "False-safe"),
         ("access_accuracy_vs_truth", "Map acc."), ("same_nearest_hospital", "Same hosp."), ("mae_min", "MAE (min)")]
lines = ["\\begin{tabular}{l" + "c" * len(acols) + "}", "\\toprule",
         "Network & " + " & ".join(h for _, h in acols) + " \\\\", "\\midrule"]
for m in ["normal", "truth"] + [m for m in ORDER if m in acc.index]:
    if m not in acc.index:
        continue
    vals = [fmt(acc.loc[m, c], 2) if c == "mae_min" else fmt(100 * acc.loc[m, c], 1) for c, _ in acols]
    lines.append(NAMES[m] + " & " + " & ".join(vals) + " \\\\")
    if m == "truth":
        lines.append("\\midrule")
lines += ["\\bottomrule", "\\end{tabular}"]
(out / "access_table.tex").write_text("\n".join(lines) + "\n")
t = acc.loc["truth"]
(out / "stats.tex").open("a").write(
    f"\\newcommand{{\\pctWithinNormal}}{{{100 * acc.loc['normal', 'pop_within_threshold']:.1f}}}\n"
    f"\\newcommand{{\\pctWithinFlood}}{{{100 * t['pop_within_threshold']:.1f}}}\n"
    f"\\newcommand{{\\pctCutFlood}}{{{100 * t['pop_cut_off']:.1f}}}\n"
    f"\\newcommand{{\\pctFalseSafeNormal}}{{{100 * acc.loc['normal', 'false_safe']:.1f}}}\n"
    + (f"\\newcommand{{\\pctFalseSafeTGAT}}{{{100 * acc.loc['tgat', 'false_safe']:.1f}}}\n" if "tgat" in acc.index else "")
    + (f"\\newcommand{{\\pctFalseSafeHybrid}}{{{100 * acc.loc['tgat_sage', 'false_safe']:.1f}}}\n" if "tgat_sage" in acc.index else ""))

# ---------------------------------------------------------------- map of the worst scenario
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

s = int(np.argmax([(pregnolato_speed_factor(d) == 0).sum() for d in b.scen_depth]))
d0, _, _ = nearest_hospital(b, np.ones(b.n_edges))
d1, _, _ = nearest_hospital(b, pregnolato_speed_factor(b.scen_depth[s]))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True, sharey=True, constrained_layout=True)
cap = 2 * float(macros["accessMin"])
for a, d, title in [(ax[0], d0, "(a) Normal day"), (ax[1], d1, f"(b) Storm, {times.iloc[b.scen_t[s]]:%d %b %Y}")]:
    m = a.scatter(b.nodes.lon, b.nodes.lat, c=np.clip(np.nan_to_num(d / 60, posinf=cap), 0, cap), s=0.6,
                  cmap="viridis_r", vmin=0, vmax=cap, rasterized=True)
    a.scatter(b.hosp.lon, b.hosp.lat, marker="+", c="red", s=14, linewidths=0.8, label="Hospital")
    a.set_title(title, fontsize=9)
    a.set_xlabel("Longitude", fontsize=8)
    a.tick_params(labelsize=7)
ax[0].set_ylabel("Latitude", fontsize=8)
ax[0].legend(fontsize=7, loc="lower left")
cb = fig.colorbar(m, ax=ax, shrink=0.9)
cb.set_label(f"Minutes to nearest hospital ({cap:.0f} = cut off)", fontsize=8)
cb.ax.tick_params(labelsize=7)
fig.savefig(out / "access_map.pdf", dpi=300)
fig.savefig(out / "access_map.png", dpi=200)
print("wrote", sorted(p.name for p in out.iterdir()))
