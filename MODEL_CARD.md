# Model Card — F26-14 Drug-Response Predictors

## Model details

- **Project:** Drug Response Prediction Under Unseen Cell-Type Shift (Group F26-14, AI2002, BDS-5A, FAST-NUCES Lahore)
- **Version:** 1.0, final course submission (December 2026)
- **Model type:** multi-output regression. Each model predicts **20 PCA scores** of a control-adjusted transcriptional response, not raw gene expression.
- **Training framework:** scikit-learn 1.9.1; PyTorch checkpoint for the Morgan MLP. Random seed 42.
- **Saved artifacts:** `models/ridge_model.joblib`, `drug_dose_ridge_model.joblib`, `random_forest_model.joblib`, `extra_trees_model.joblib`, `morgan_ridge_model.joblib`, `morgan_mlp_model.pt`, `morgan_mlp_weights.npz`.

The project compares eight predictors. **Ridge is the best-scoring model**; the others are reported baselines and alternatives.

| Predictor | Input | Notes |
|---|---|---|
| Ridge | drug one-hot + log10 dose | α = 10; lowest RMSE |
| Morgan MLP | 2,049-bit Morgan fingerprint + log10 dose | 2,049 → 128 → 64 → 20, ReLU, dropout 0.2, 271,956 parameters; outputs standardized |
| Drug-Dose Ridge | one-hot (drug, dose) pair | α = 1 |
| Global Mean | none | mean source response; the baseline to beat |
| Morgan Ridge | fingerprint + log10 dose | α = 100 |
| Random Forest | drug one-hot + log10 dose | 200 trees, depth 20 |
| Extra Trees | drug one-hot + log10 dose | 300 trees, depth 10 |
| Source Drug-Dose Mean | drug, dose | mean of A549 + MCF7 responses |

## Intended use

**In scope**
- Research and teaching: measuring whether drug-response patterns learned in A549 and MCF7 transfer to an unseen cell line (K562).
- Predicting the 20-dimensional response for a drug and dose that appear in the training grid, for analysis and comparison.

**Out of scope**
- Clinical use, patient-level inference, or treatment recommendation.
- Unseen drugs or doses outside 10, 100, 1,000, 10,000 nM.
- Other cell types, tissues, or donors.
- Recovering gene-level expression or claiming biological mechanism.
- Uncertainty estimation or causal inference.

**Users:** researchers and students. This model is not intended for end users or deployment.

## Training data

- **Source:** sci-Plex3, GEO accession GSM4150378 (Srivatsan et al., *Science*, 2020).
- **Cell lines:** A549 (lung) and MCF7 (breast) only.
- **Design:** 188 compounds × 4 doses (10–10,000 nM) × 2 replicates at 24 hours.
- **Rows:** 2,984 source conditions. Conditions with fewer than 20 cells were removed.
- **Response construction:** pseudobulk per `(cell line, drug, dose, replicate)`, CPM, log1p, minus the matched vehicle control from the same cell line and replicate. This is a control-adjusted log-expression response, not an exact log fold-change.
- **Gene selection (source only):** 110,983 → 12,947 (expressed in ≥1% of source cells) → 3,033 (≥5% and replicate r ≥ 0.20) → top 2,000 by response variance.
- **Representation:** PCA fitted on the 2,984 × 2,000 source matrix; 20 components used, keeping 41.37% of source variance. K562 was projected, never refitted.
- **Chemical features:** SMILES from PubChem, validated with RDKit, radius-2 Morgan fingerprints of 2,048 bits (188/188 valid and unique).

**K562 was not used for gene selection, PCA, hyperparameter tuning, model selection, or fitting.** All settings were chosen by A549↔MCF7 source-swap validation.

## Evaluation data

- **Target:** K562 (leukemia), never seen in training.
- **Rows:** 1,497 raw K562 conditions → **751 replicate-averaged conditions** (746 with two replicates, 5 with one).
- **Metrics:** RMSE, MAE, pooled R², pooled Pearson r, and mean per-component R² over the 20 outputs.

### Headline results (751 K562 conditions)

| Model | RMSE | MAE | Pooled R² | Pooled r | Mean PC R² |
|---|---|---|---|---|---|
| Ridge | **2.3565** | 1.5570 | **0.1142** | 0.3935 | −0.6613 |
| Morgan MLP | 2.3893 | **1.5374** | 0.0894 | 0.3031 | −0.6384 |
| Drug-Dose Ridge | 2.4930 | 1.6152 | 0.0086 | **0.4588** | −1.1066 |
| Global Mean | 2.5049 | 1.5440 | −0.0009 | −0.1171 | −0.6514 |
| Morgan Ridge | 2.5180 | 1.6285 | −0.0113 | 0.3961 | −0.8332 |
| Random Forest | 2.6333 | 1.6133 | −0.1062 | 0.4328 | −1.1832 |
| Extra Trees | 2.6564 | 1.6027 | −0.1256 | 0.3663 | −1.3377 |
| Source Drug-Dose Mean | 2.9350 | 1.7605 | −0.3741 | 0.4426 | −1.9853 |

- Ridge beats the global mean by only **0.1484 RMSE** (95% drug-cluster bootstrap interval [0.0225, 0.2968]).
- Ridge vs Morgan MLP is **not separable**: difference +0.0328, interval [−0.0245, 0.0934].
- Ridge has positive R² on **2 of 20 components** (PC1 0.3415, PC2 0.3572); PC1+PC2 explain 24.12% of source variance. The other 18 components are predicted worse than their own mean.
- K562 replicate agreement is **r = 0.079** (A549 0.247, MCF7 0.536), which caps achievable accuracy.

## Factors affecting performance

- **Dose:** error is lowest at 10–100 nM and highest at 10,000 nM; the global mean is competitive at low doses.
- **Response strength:** learned models beat the global mean only for the strongest responses.
- **Drug:** RMSE ranges from 1.27 (SRT2104) to 5.24 (Flavopiridol) for Ridge; histone-deacetylase inhibitors correlate well but still have RMSE ≈ 2.8–3.0.
- **Replicate completeness:** five single-replicate conditions slightly inflate error; removing them lowers every model's RMSE without changing the ranking.
- **Cell line:** the only held-out line is K562; no claim is made about other cell types.

No demographic or patient attributes are present, so demographic fairness metrics do not apply.

## Limitations

1. One held-out cell line only. The result may not generalize to other lines, tissues, or patients.
2. The 20 components keep 41.37% of source variance; gene-level detail is lost.
3. Pseudobulk averaging hides cell-to-cell variation.
4. PCA was fitted on both source lines before the A549/MCF7 swaps, so source-swap validation is not fully independent.
5. Response-strength groups are defined from observed K562 values and are descriptive only.
6. Morgan fingerprints describe chemical structure, not K562 biology.
7. Bootstrap intervals reflect drug sampling within K562 only, not other cell lines or training runs.
8. The target cell line is noisy, so small RMSE differences should not be over-interpreted.
9. The Morgan MLP training notebook is not included in the submission; the architecture is confirmed from saved weight shapes, and dropout placement cannot be read from the weights.

## Caveats and recommendations

- Treat all outputs as **20 abstract response components**, not gene activity. Do not interpret individual PC scores biologically without further analysis.
- Do not use this model for any clinical or treatment decision.
- When applying the approach to a new cell line, refit gene selection and PCA inside the training folds and report the target line's own replicate agreement.
- Prefer Ridge for a small, stable baseline under cell-type shift; do not claim it is superior to the Morgan MLP, because the paired bootstrap interval includes zero.

## How to use

```bash
python scripts/predict.py --drug "Trametinib" --dose 1000 --model ridge --compare
```

Output: 20 PC scores for the predicted K562 response, optionally next to the measured values. Doses are 10, 100, 1,000 or 10,000 nM.

## Reproduction

```bash
python scripts/predict.py --verify
python scripts/reproduce.py
```

The final notebook (`notebooks/F26-14.ipynb`) regenerates every table and figure and asserts the eight RMSE values match the report within 0.001.

## Data and contact

- **Data:** GEO GSM4150378; small-molecule structures from PubChem. Raw matrix (≈2.9 GB) is not included; processed arrays are in `data/processed/`.
- **Contact:** Group F26-14, AI2002, FAST-NUCES Lahore. See `README.md` for team and course details.
- **License:** none has been declared for this coursework repository; all rights remain with the authors.
