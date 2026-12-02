"""Create report figures and LaTeX tables directly from the saved result files.

Run from anywhere:  python report/build_report_assets.py
Writes report/figures/*.png and report/generated_tables.tex
"""
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIG_OUT = ROOT / "report" / "figures"
FIG_OUT.mkdir(exist_ok=True)

for name in ["fig2_error_by_dose_and_strength.png", "fig3_per_pc_bootstrap_correlation.png",
             "fig4_error_vs_response_magnitude.png", "fig_model_comparison.png"]:
    shutil.copy(ROOT / "results" / "figures" / name, FIG_OUT / name)

plt.rcParams.update({"font.size": 9, "savefig.dpi": 300})

variance = np.load(DATA / "pca_explained_variance_ratio.npy")
recon = pd.read_csv(DATA / "reconstruction_results.csv")
held = pd.read_csv(DATA / "heldout_drug_benchmark.csv")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
cumulative = np.cumsum(variance) * 100
ax[0].plot(np.arange(1, len(cumulative) + 1), cumulative, color="black")
ax[0].scatter([20], [cumulative[19]], color="black", zorder=3)
ax[0].annotate(f"20 PCs: {cumulative[19]:.2f}%", (20, cumulative[19]), xytext=(32, cumulative[19] - 9),
               arrowprops={"arrowstyle": "-", "lw": 0.6})
ax[0].set_xlabel("Number of principal components")
ax[0].set_ylabel("Cumulative source variance explained (%)")
ax[0].set_title("PCA fitted on A549 + MCF7")
ax[0].grid(alpha=0.25)
ax[1].plot(recon["components"], recon["A549_r2"], marker="o", label="A549 (source)")
ax[1].plot(recon["components"], recon["MCF7_r2"], marker="o", label="MCF7 (source)")
ax[1].plot(held["components"], held["heldout_source_drugs_r2"], marker="s", linestyle="--", color="black",
           label="Held-out source drugs")
ax[1].plot(recon["components"], recon["K562_r2"], marker="o", color="tab:red", label="K562 (unseen)")
ax[1].set_xlabel("Number of principal components")
ax[1].set_ylabel("Reconstruction R$^2$")
ax[1].set_title("Reconstruction of response profiles")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_OUT / "fig_pca_reconstruction.png", bbox_inches="tight")
plt.close()

avg = pd.read_csv(TABLES / "k562_results_replicate_averaged.csv").set_index("model")
raw = pd.read_csv(TABLES / "k562_results_raw_rows.csv").set_index("model")
by_dose = pd.read_csv(TABLES / "errors_by_dose.csv")
by_quartile = pd.read_csv(TABLES / "errors_by_response_quartile.csv")
by_drug = pd.read_csv(TABLES / "errors_by_drug.csv")
by_pc = pd.read_csv(TABLES / "errors_by_pc.csv")
boot_rmse = pd.read_csv(TABLES / "bootstrap_model_rmse.csv").set_index("model")
boot_cmp = pd.read_csv(TABLES / "bootstrap_paired_comparisons.csv")
rep = pd.read_csv(TABLES / "replicate_sensitivity.csv").set_index("model")
robust = pd.read_csv(TABLES / "drug_level_robustness.csv").set_index("model")
refit = pd.read_csv(TABLES / "refit_reproducibility_check.csv")

MACRO = {"Ridge": "Ridge", "Morgan MLP": "MorganMLP", "Drug-Dose Ridge": "DrugDoseRidge",
         "Global Mean": "GlobalMean", "Morgan Ridge": "MorganRidge", "Random Forest": "RandomForest",
         "Extra Trees": "ExtraTrees", "Source Drug-Dose Mean": "SourceMean"}

out = []

def macro(name, value):
    out.append(f"\\newcommand{{\\{name}}}{{{value}}}")

def f4(x):
    return f"{x:.4f}".replace("-", "$-$")

for model, key in MACRO.items():
    macro(key + "RMSE", f"{avg.loc[model, 'RMSE']:.4f}")
    macro(key + "MAE", f"{avg.loc[model, 'MAE']:.4f}")
    macro(key + "Rp", f4(avg.loc[model, "R2_pooled"]))
    macro(key + "Pe", f4(avg.loc[model, "Pearson_pooled"]))
    macro(key + "Ru", f4(avg.loc[model, "R2_PC_uniform"]))
    macro(key + "RMSEraw", f"{raw.loc[model, 'RMSE']:.4f}")

ridge_pc = by_pc[by_pc["model"] == "Ridge"].set_index("PC")
mlp_pc = by_pc[by_pc["model"] == "Morgan MLP"].set_index("PC")
macro("RidgePCone", f4(ridge_pc.loc[1, "R2_pooled"]))
macro("RidgePCtwo", f4(ridge_pc.loc[2, "R2_pooled"]))
macro("RidgePosPC", int((ridge_pc["R2_pooled"] > 0).sum()))
macro("MLPPosPC", int((mlp_pc["R2_pooled"] > 0).sum()))
macro("MLPPCone", f4(mlp_pc.loc[1, "R2_pooled"]))
macro("MLPPCtwo", f4(mlp_pc.loc[2, "R2_pooled"]))
macro("MLPPCeighteen", f4(mlp_pc.loc[18, "R2_pooled"]))

for _, row in boot_cmp.iterrows():
    tag = {"Morgan MLP - Ridge": "MLP", "Drug-Dose Ridge - Ridge": "DDR", "Global Mean - Ridge": "GM"}[row["comparison"]]
    macro(f"Boot{tag}diff", f"{row['observed_difference']:+.4f}".replace("-", "$-$"))
    macro(f"Boot{tag}lo", f4(row["CI_2.5"]))
    macro(f"Boot{tag}hi", f4(row["CI_97.5"]))

ridge_drugs = by_drug[by_drug["model"] == "Ridge"].reset_index(drop=True)
best = ridge_drugs.nsmallest(1, "RMSE").iloc[0]
worst = ridge_drugs.nlargest(1, "RMSE").iloc[0]
macro("BestDrug", best["drug"].split(" (")[0])
macro("BestDrugRMSE", f"{best['RMSE']:.4f}")
macro("WorstDrug", worst["drug"].split(" HCl")[0])
macro("WorstDrugRMSE", f"{worst['RMSE']:.4f}")

for model, key in [("Ridge", "Ridge"), ("Morgan MLP", "MLP")]:
    macro(key + "MedDrug", f"{robust.loc[model, 'median_drug_RMSE']:.4f}")
    macro(key + "PNineDrug", f"{robust.loc[model, 'p90_drug_RMSE']:.4f}")
    macro(key + "MaxDrug", f"{robust.loc[model, 'max_drug_RMSE']:.4f}")
macro("RidgeAllRep", f"{rep.loc['Ridge', 'all_751_RMSE']:.4f}")
macro("RidgeTwoRep", f"{rep.loc['Ridge', 'two_replicate_746_RMSE']:.4f}")
macro("RefitMaxDiff", f"{refit['max_abs_diff_vs_saved'].max():.1f}")

def bold_min(values, fmt="{:.4f}"):
    low = min(values)
    return [("\\textbf{" + fmt.format(v) + "}") if v == low else fmt.format(v) for v in values]

order = avg.sort_values("RMSE").index.tolist()
inputs = {"Ridge": "drug + log dose", "Morgan MLP": "fingerprint + log dose", "Drug-Dose Ridge": "drug-dose pair",
          "Global Mean": "none", "Morgan Ridge": "fingerprint + log dose", "Random Forest": "drug + log dose",
          "Extra Trees": "drug + log dose", "Source Drug-Dose Mean": "drug-dose pair"}
best_rmse = avg["RMSE"].min()
best_mae = avg["MAE"].min()
best_r2 = avg["R2_pooled"].max()
best_pe = avg["Pearson_pooled"].max()
best_ru = avg["R2_PC_uniform"].max()

def mark(value, best_value, fmt="{:.4f}"):
    text = fmt.format(value).replace("-", "$-$")
    return "\\textbf{" + text + "}" if value == best_value else text

lines = ["\\begin{tabular}{@{}llrrrrrr@{}}", "\\toprule",
         "Model & Input & RMSE & MAE & Pooled $R^2$ & Pooled $r$ & Mean PC $R^2$ & RMSE, raw rows \\\\", "\\midrule"]
for m in order:
    lines.append(f"{m} & {inputs[m]} & {mark(avg.loc[m, 'RMSE'], best_rmse)} & {mark(avg.loc[m, 'MAE'], best_mae)} & "
                 f"{mark(avg.loc[m, 'R2_pooled'], best_r2)} & {mark(avg.loc[m, 'Pearson_pooled'], best_pe)} & "
                 f"{mark(avg.loc[m, 'R2_PC_uniform'], best_ru)} & {raw.loc[m, 'RMSE']:.4f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
out.append("\\newcommand{\\TableResults}{%\n" + "\n".join(lines) + "}")

def pivot_table(df, index, columns_order, label_col, label_fmt):
    wide = df.pivot(index=index, columns="model", values="RMSE")
    rows = ["\\begin{tabular}{@{}l" + "r" * len(columns_order) + "@{}}", "\\toprule",
            label_col + " & " + " & ".join(columns_order) + " \\\\", "\\midrule"]
    for idx in wide.index:
        vals = [wide.loc[idx, c] for c in columns_order]
        rows.append(label_fmt(idx) + " & " + " & ".join(bold_min(vals)) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)

focus = ["Ridge", "Morgan MLP", "Drug-Dose Ridge", "Global Mean"]
n_by_dose = by_dose[by_dose["model"] == "Ridge"].set_index("dose_nM")["n"]
out.append("\\newcommand{\\TableDose}{%\n" + pivot_table(
    by_dose, "dose_nM", focus, "Dose (nM)",
    lambda d: f"{int(d):,}".replace(",", "{,}") + f" ({int(n_by_dose[d])})") + "}")
n_by_q = by_quartile[by_quartile["model"] == "Ridge"].set_index("quartile")["n"]
out.append("\\newcommand{\\TableQuartile}{%\n" + pivot_table(
    by_quartile, "quartile", focus, "Observed response strength",
    lambda q: f"{q} ({int(n_by_q[q])})") + "}")

lines = ["\\begin{tabular}{@{}lrr@{}}", "\\toprule", "Comparison & Difference in RMSE & 95\\% interval \\\\", "\\midrule"]
for _, row in boot_cmp.iterrows():
    lines.append(f"{row['comparison'].replace(' - ', ' $-$ ')} & {row['observed_difference']:+.4f} & "
                 f"[{row['CI_2.5']:.4f}, {row['CI_97.5']:.4f}] \\\\".replace("-0", "$-$0").replace("+0", "$+$0"))
lines += ["\\bottomrule", "\\end{tabular}"]
out.append("\\newcommand{\\TableBoot}{%\n" + "\n".join(lines) + "}")

lines = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule", "Model & RMSE, 751 conditions & RMSE, 746 two-replicate conditions & Difference \\\\", "\\midrule"]
for m in focus:
    a, b = rep.loc[m, "all_751_RMSE"], rep.loc[m, "two_replicate_746_RMSE"]
    lines.append(f"{m} & {a:.4f} & {b:.4f} & {a - b:.4f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
out.append("\\newcommand{\\TableReplicate}{%\n" + "\n".join(lines) + "}")

lines = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule", "Model & Median drug RMSE & 90th percentile & Maximum \\\\", "\\midrule"]
for m in focus:
    lines.append(f"{m} & {robust.loc[m, 'median_drug_RMSE']:.4f} & {robust.loc[m, 'p90_drug_RMSE']:.4f} & {robust.loc[m, 'max_drug_RMSE']:.4f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
out.append("\\newcommand{\\TableRobust}{%\n" + "\n".join(lines) + "}")

def tidy(name):
    return re.sub(r"\s*\(.*", "", name).replace("&", "\\&")

lowest = ridge_drugs.nsmallest(5, "RMSE")
highest = ridge_drugs.nlargest(5, "RMSE")
lines = ["\\begin{tabular}{@{}lrlr@{}}", "\\toprule", "Lowest error & RMSE & Highest error & RMSE \\\\", "\\midrule"]
for (_, a), (_, b) in zip(lowest.iterrows(), highest.iterrows()):
    lines.append(f"{tidy(a['drug'])} & {a['RMSE']:.4f} & {tidy(b['drug'])} & {b['RMSE']:.4f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
out.append("\\newcommand{\\TableDrugs}{%\n" + "\n".join(lines) + "}")

top_corr = ridge_drugs.nlargest(3, "Pearson_pooled")
macro("TopCorrDrugs", ", ".join(tidy(d) for d in top_corr["drug"]))
macro("TopCorrOne", f"{top_corr.iloc[0]['Pearson_pooled']:.2f}")

from scipy.stats import spearmanr

test_meta = pd.read_csv(DATA / "k562_test_conditions.csv")
pc_cols = [f"PC{i + 1}" for i in range(20)]

def average_replicates(array):
    frame = test_meta[["product_name", "dose"]].copy()
    frame[pc_cols] = array
    return frame.groupby(["product_name", "dose"])[pc_cols].mean().to_numpy()

truth_avg = average_replicates(np.load(DATA / "X_k562_pca20.npy"))
macro("TruthStd", f"{truth_avg.std():.2f}")
saved = {"Ridge": "phase2_pred_ridge_k562.npy", "Drug-Dose Ridge": "phase2_pred_drug_dose_ridge_k562.npy",
         "Random Forest": "phase2_pred_random_forest_k562.npy", "Extra Trees": "phase2_pred_extra_trees_k562.npy",
         "Morgan Ridge": "phase3_pred_morgan_ridge_k562.npy", "Morgan MLP": "phase3_pred_morgan_mlp_k562.npy"}
for model, file in saved.items():
    macro(MACRO[model] + "Std", f"{average_replicates(np.load(DATA / file)).std():.2f}")

validation_rmse = {"Drug-Dose Ridge": 3.9134, "Random Forest": 3.9980, "Ridge": 4.0548,
                   "Morgan Ridge": 4.0646, "Extra Trees": 4.1293, "Morgan MLP": 4.1423}
names = list(validation_rmse)
rho = spearmanr([validation_rmse[n] for n in names], [avg.loc[n, "RMSE"] for n in names]).statistic
macro("SpearmanRho", f"{rho:.2f}")

condition = pd.read_csv(TABLES / "errors_by_condition.csv")
ridge_c = condition[condition["model"] == "Ridge"].set_index(["drug", "dose_nM"])["condition_RMSE"]
mlp_c = condition[condition["model"] == "Morgan MLP"].set_index(["drug", "dose_nM"])["condition_RMSE"]
gap = mlp_c - ridge_c
macro("MLPbetterN", int((gap < 0).sum()))
macro("YMgapTen", f"{gap[('YM155 (Sepantronium Bromide)', 10.0)]:.2f}".replace("-", "$-$"))
macro("YMgapHundred", f"{gap[('YM155 (Sepantronium Bromide)', 100.0)]:.2f}".replace("-", "$-$"))
macro("QuisGapTenK", f"{gap[('Quisinostat (JNJ-26481585) 2HCl', 10000.0)]:.2f}")

cumulative_var = np.cumsum(variance) * 100
for n in [2, 5, 10, 20, 50, 100]:
    macro(f"CumVar{['Two','Five','Ten','Twenty','Fifty','Hundred'][[2,5,10,20,50,100].index(n)]}", f"{cumulative_var[n - 1]:.2f}")

(ROOT / "report" / "generated_tables.tex").write_text("\n".join(out) + "\n")
print("Wrote", len(out), "macro/table definitions and", len(list(FIG_OUT.glob('*.png'))), "figures")
print("Top correlation drugs (Ridge):", [(tidy(r['drug']), round(r['Pearson_pooled'], 3)) for _, r in top_corr.iterrows()])
print("Best/worst drug:", best["drug"], round(best["RMSE"], 4), "|", worst["drug"], round(worst["RMSE"], 4))
