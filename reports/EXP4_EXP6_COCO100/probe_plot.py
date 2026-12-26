from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.2,3.6))
for ax, f in zip(axes, sorted((root/"probe").glob("case_*.json")), strict=True):
    case = json.loads(f.read_text())
    for idx, (label, marker) in enumerate([("BLANK","o"),("MISMATCH","s")]):
        vals = {r["position"]:r["distribution_js"] for r in case["conditions"] if r["condition"]==label}
        ax.plot(["Repeated fact","Other fact"], [vals[q] for q in case["positions"]], marker=marker, label=label)
    ax.set_title(f'COCO {case["image_id"]}, F{case["forward"]}')
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("JS relative to real image (nat)")
axes[1].legend()
fig.tight_layout()
fig.savefig(root/"figures/12_paired_visual_sensitivity.png",dpi=150)
