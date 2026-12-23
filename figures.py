"""Regenerate the README panels from aggregate reference data only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
OUT = ROOT / "outputs"
navy, teal, red = "#163552", "#007F77", "#BF4432"


def draw():
    OUT.mkdir(exist_ok=True)
    models = json.loads((REF / "models.json").read_text())
    missing = json.loads((REF / "missing.json").read_text())["hard_vs_marginal"]
    h = pd.read_csv(REF / "hourly_brier_gain.csv")
    plt.rcParams.update({"text.color":navy, "axes.labelcolor":navy, "axes.edgecolor":"#B2C3CD",
                         "axes.spines.top":False, "axes.spines.right":False, "font.size":10})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.85), layout="constrained")
    fig.get_layout_engine().set(w_pad=.18, h_pad=.18, wspace=.04)
    a,b,c = axes
    for ax,title in zip(axes,["Destination accuracy", "Forecast horizon", "Missing fields"]):
        ax.set_title(title, loc="left", weight="bold", pad=14)
        ax.tick_params(colors=navy, length=0, pad=6)
        ax.spines[["left","bottom"]].set_visible(False)
        ax.grid(axis="x", alpha=.14)
        ax.set_axisbelow(True)
    values = [100*models[k]["top1"] for k in ("learned","feature_augmented","action_transformer","routine")]
    bars = a.barh(["AR-MPP","Features","Transformer","Routine"],values,
                  color=[teal,"#7792A6","#7792A6","#7792A6"],height=.46)
    a.bar_label(bars, fmt="%.2f", padding=4)
    a.invert_yaxis()
    a.set(xlim=(0,55),xlabel="Top-1 at event time (%)")
    a.set_xticks([0,20,40])
    b.axhline(0, color=navy, lw=1)
    b.fill_between(h.horizon_hours,h.ci_lower,h.ci_upper,color=teal,alpha=.16)
    b.plot(h.horizon_hours,h.improvement,color=teal,lw=2)
    b.set(xlabel="Time ahead",xticks=[6,24,72,168],xticklabels=["6 h","1 d","3 d","7 d"],
          ylabel="Brier score gain",ylim=(-.009,.02))
    b.text(48,.012,"AR-MPP better",color=teal,weight="bold")
    b.text(48,-.008,"Routine better",color=navy,weight="bold")
    points=h[h.horizon_hours.isin([6,24,72,168])]
    b.scatter(points.horizon_hours,points.improvement,color=teal,edgecolors="white",zorder=3)
    for i,k in enumerate(["action_type","target_category"]):
        d = missing[k]["marginal_minus_argmax"]
        x = -d["mean_difference"]
        c.hlines(i,-d["ci_upper"],-d["ci_lower"],lw=2,color=red)
        c.scatter(x,i,color=red,s=56)
        c.text(x,i+.13,f"{x:.3f}",ha="center",weight="bold")
    c.set(yticks=[0,1],yticklabels=["Type","Category"],ylim=(-.45,1.5),
          xticks=[0,.05,.10,.15],xlim=(0,.155),xlabel="NLL gain over hard imputation")
    for ext in ("png","pdf"):
        fig.savefig(OUT / ("results."+ext),dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()
