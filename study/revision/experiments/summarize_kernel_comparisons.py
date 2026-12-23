"""Generate matched-kernel tables; retain all prespecified metrics and budgets."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).parent;ROOT=HERE.parents[2]
OUT=HERE.parent/"revised-manuscript"
primary=json.loads((ROOT/"study/experiments/results/lampp_v1_nested_converged/nested_results.json").read_text())
diagnostics={f:json.loads((HERE/f"results/kernel_diagnostics/{f}/results.json").read_text()) for f in ["lognormal","weibull","gamma"]}
fits={f:json.loads((HERE/f"results/kernel_comparisons/{f}/results.json").read_text()) for f in ["weibull","gamma"]}
assert all(d["status"]=="complete" for d in [*diagnostics.values(),*fits.values()])
# Reconstruct original NLL from its paired difference, independent of fold sizes.
baseline=fits["weibull"]["mean_user_nll"]+fits["weibull"]["gain_over_log_normal"]
lines=[r"\subsection{Matched action-delay kernel comparison}",r"\label{app:kernels}",
r"We replaced only the action-delay density and its CDF, retaining the routine lognormal hazard, exact-target allocation, action magnitude, active-action rules, features and candidate sets. For Weibull and Gamma kernels, the log scale is $b+\mathbf a_i^\top\boldsymbol\theta$, with one shared shape $k=\operatorname{softplus}(r)+0.05$. All three variants have 147 trainable parameters. The alternatives start at shape two with scales chosen for an eight-hour median, matching the original lognormal median initialization (log-scale dispersion 0.85). Each uses the same five outer user folds, four inner folds, L2 grid, learning rate, clipping, 480-epoch cap and patience 48. Inner validation selects L2 and the median best epoch for outer refitting; no outer-test score selects a kernel hyperparameter.",
r"The Weibull density is $k s^{-1}(\tau/s)^{k-1}\exp[-(\tau/s)^k]$, and its CDF is $1-\exp[-(\tau/s)^k]$. The Gamma density is $\tau^{k-1}\exp(-\tau/s)/(\Gamma(k)s^k)$, with the regularized incomplete-gamma CDF. Exposure remains $\alpha_i\{F_i(b)-F_i(a)\}$. Numerical integration and gradient checks precede fitting. The Gamma CDF shape derivative uses double-precision central differences with step $10^{-4}\max(1,k)$; its scaled-delay derivative is analytic. Weibull was fitted on CPU and Gamma on GPU after a 20-epoch CPU/GPU check gave a mean-loss difference below $1.4\times10^{-7}$. This is a matched-budget predictive comparison, not proof of globally optimal fits or a universal behavioral distribution.",
r"\begin{table*}[pos=htbp]\centering\small",
r"\caption{Matched action-delay kernels. Lower NLL/Brier and higher ranking scores are better. NLL differences are relative to lognormal with paired 95\% user-bootstrap intervals. NLL uses 781 users; rankings use 772 users with observed events. Brier uses 780, 775, 772 and 772 users at 6, 24, 72 and 168 hours, respectively, with the original online-landmark definition.}",
r"\label{tab:kernels}",r"\begin{tabular}{@{}lrrr@{}}\toprule",r"Metric & Lognormal & Weibull & Gamma \\\midrule",
f"Joint NLL & {baseline:.4f} & {fits['weibull']['mean_user_nll']:.4f} & {fits['gamma']['mean_user_nll']:.4f} "+r" \\"]
cells=[]
for f in ["weibull","gamma"]:
    r=fits[f];cells.append(f"{(-r['gain_over_log_normal']):.4f} [{-r['gain_ci95'][1]:.4f}, {-r['gain_ci95'][0]:.4f}]")
lines.append("NLL difference & Reference & "+" & ".join(cells)+r" \\")
for metric,label in [("top1","Conditional Top-1"),("mrr","Conditional MRR"),*((f"brier_{h}h",f"Brier, {h} h") for h in [6,24,72,168])]:
    lines.append(label+" & "+" & ".join(f"{diagnostics[f]['metrics'][metric]['learned']:.4f}" for f in diagnostics)+r" \\")
lines.extend([r"\bottomrule\end{tabular}\end{table*}"])
cap={"lognormal":sum(e==480 for f in primary["folds"] for v in f["learned"]["inner"].values() for e in v["fold_epochs"])}
for family in fits:cap[family]=sum(e==480 for f in fits[family]["folds"] for v in f["inner"].values() for e in v["fold_epochs"])
lines.append(f"Of the 60 inner fits per family, {cap['lognormal']} lognormal, {cap['weibull']} Weibull and {cap['gamma']} Gamma fits selected their best epoch at the 480-epoch cap. Thus convergence beyond the matched budget is not established. "+r"All fitted scores and checked gradients were finite. The final shared shapes ranged from "+f"{min(f['shape'] for f in fits['weibull']['folds']):.2f}--{max(f['shape'] for f in fits['weibull']['folds']):.2f} for Weibull and {min(f['shape'] for f in fits['gamma']['folds']):.2f}--{max(f['shape'] for f in fits['gamma']['folds']):.2f} for Gamma. "+r"All families improve 6-hour Brier loss relative to Routine-MTPP, have differences spanning zero at 24 hours, and worsen 72- and 168-hour loss under pointwise paired 95\% user-bootstrap intervals. Kernel flexibility alone therefore does not remove the long-horizon limitation.")
(OUT/"kernel_comparison.tex").write_text("\n\n".join(lines)+"\n",encoding="utf8")
(HERE/"results/kernel_comparison_summary.json").write_text(json.dumps({"baseline_nll":baseline,"best_epoch_at_cap":cap,"diagnostics":{k:v['metrics'] for k,v in diagnostics.items()}},indent=2))
print(json.dumps({"baseline_nll":baseline,"best_epoch_at_cap":cap}))
