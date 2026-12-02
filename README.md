# F26-14: Drug Response Prediction Under Unseen Cell-Type Shift

AI2002 Artificial Intelligence, BDS-5A, FAST-NUCES Lahore. Final submission (Phase 6).

Group: Hannan Khan (lead, 24L-2550), Sadeem Arshad (24L-2502), Saaif Suleman (24L-2606).
Instructor: Dr. Hajra Waheed. TA: Saad bin Ather.

## What this project does

Data: sci-Plex3 (GEO GSM4150378), 188 drugs at four doses in three cancer cell lines (A549, MCF7, K562).

Question: if a model learns drug responses in A549 and MCF7, does it work on K562, a cell line it has never seen?

- Response = log1p(CPM, treated) minus log1p(CPM, matched vehicle), per cell line, drug, dose and replicate.
- 2,000 genes are chosen using A549 and MCF7 only, then compressed to 20 principal components (41.37% of source variance).
- Eight predictors are compared on 751 replicate-averaged K562 conditions.
- K562 is never used for gene filtering, PCA, tuning, model selection or fitting.

## Headline results (K562, 751 conditions)

| Model | RMSE |
|---|---|
| Ridge | 2.3565 |
| Morgan MLP | 2.3893 |
| Drug-Dose Ridge | 2.4930 |
| Global Mean | 2.5049 |
| Morgan Ridge | 2.5180 |
| Random Forest | 2.6333 |
| Extra Trees | 2.6564 |
| Source Drug-Dose Mean | 2.9350 |

Ridge is best, but the gain over the global mean is modest. Ridge is positive on only 2 of the 20 components (PC1 and PC2). The paired drug-cluster bootstrap cannot separate Ridge from the Morgan MLP (difference +0.0328, 95% interval [-0.0245, 0.0934]). The full discussion is in `F26-14.pdf`. Intended use, evaluation, limitations and caveats are in [`MODEL_CARD.md`](MODEL_CARD.md).

## Folder layout

```
F26-14.pdf                    final report (copy of report/F26-14.pdf)
README.md                     this file
requirements.txt              Python packages
report/                       LaTeX source, figures, table generator
notebooks/F26-14.ipynb        final analysis notebook (executed)
notebooks/earlier_phases/     feature-reduction and baseline notebooks
scripts/predict.py            predict with any saved model; verify all models
scripts/reproduce.py          clean re-run of the notebook plus number check
scripts/export_mlp_weights.py convert the .pt checkpoint to NumPy weights
models/                       six scikit-learn/PyTorch model files plus NumPy MLP weights
data/processed/               processed arrays, metadata, fingerprints, saved K562 predictions
results/                      tables, figures, run_summary.json
```

## Setup

Python 3.12 or newer is recommended (the results were produced on 3.13/3.14).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The joblib model files were written with scikit-learn 1.9.1. Load them with the same major version (see `requirements.txt`). PyTorch is optional: `predict.py` runs the Morgan MLP in plain NumPy from `models/morgan_mlp_weights.npz`.

## Quick start

All commands run from this folder.

1. Check the saved models (about a minute):
   ```bash
   python scripts/predict.py --verify
   ```
   It re-predicts all 1,497 K562 rows with each saved model and compares with the stored predictions. All differences should be below 1e-5.

2. Predict one drug and dose:
   ```bash
   python scripts/predict.py --list-drugs
   python scripts/predict.py --drug "Trametinib" --dose 1000 --model ridge --compare
   ```
   Models: `ridge`, `drug_dose_ridge`, `random_forest`, `extra_trees`, `morgan_ridge`, `morgan_mlp`, `global_mean`, `source_drug_dose_mean`. Doses are 10, 100, 1000 or 10000 nM. Output is 20 PC scores; `--compare` prints the measured K562 values next to them.

3. Rebuild every table and figure (about one minute):
   - Jupyter: open `notebooks/F26-14.ipynb`, choose Restart Kernel and Run All.
   - Or: `python scripts/reproduce.py`, which executes the notebook and compares the eight RMSEs with the report.

   The notebook finds the project folder by itself (it looks for `data/processed`). It refits the four treatment-only models (Ridge, Drug-Dose Ridge, Random Forest, Extra Trees), checks they match the saved predictions, and loads the saved predictions for the two Morgan models. It overwrites files in `results/` and `models/` only.

4. Rebuild the report (needs a LaTeX install with TikZ, booktabs, mathptmx):
   ```bash
   cd report
   python build_report_assets.py
   pdflatex F26-14.tex && pdflatex F26-14.tex
   ```

## Expected values after a re-run

| Check | Value |
|---|---|
| Ridge RMSE | 2.3565 |
| Morgan MLP RMSE | 2.3893 |
| Global Mean RMSE | 2.5049 |
| Components where Ridge R^2 is positive | 2 of 20 |
| Bootstrap, Morgan MLP minus Ridge | +0.0328 [-0.0245, 0.0934] |
| Variance kept by 20 PCs | 41.37% |

## Data notes

- `data/processed/` holds the processed arrays (pseudobulk response, PCA scores, metadata, validated drug SMILES, Morgan fingerprints, frozen K562 predictions). This is all that is needed to run the notebook and scripts.
- The raw GEO matrix (about 2.9 GB, GSM4150378) is needed only to re-run the first feature-reduction notebook. It is not included.
- Random seed is 42 everywhere. The bootstrap uses 2,000 resamples of the 188 drugs.

## Known gaps

- The Morgan MLP source-validation RMSEs and the learned-embedding MLP details come from the Phase 4 notes and were not re-run here.
- The Morgan MLP architecture is confirmed from the weight shapes (2049 -> 128 -> 64 -> 20, ReLU). The dropout placement shown in the report is the usual one and cannot be read from the weights.

## Troubleshooting

- `ModuleNotFoundError`: run `pip install -r requirements.txt` inside the active environment.
- Joblib load warning about versions: install the scikit-learn version listed in `requirements.txt`.
- Notebook cannot find data: start Jupyter from this folder, or from any folder inside it.
- Very old pandas or numpy fail on the notebook: use the versions in `requirements.txt`.

## Limitations

One held-out cell line only. Twenty components keep 41.37% of source variance, so gene-level detail is lost. K562 replicate agreement is low (r = 0.079), which caps what any model can score. This is a transcriptional study in cell lines. It makes no causal, mechanistic or clinical claim.
