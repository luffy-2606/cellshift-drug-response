"""Predict the 20-PC drug response for one drug and dose, or check every saved model.

Examples
    python scripts/predict.py --list-drugs
    python scripts/predict.py --drug "Trametinib" --dose 1000
    python scripts/predict.py --drug "Trametinib" --dose 1000 --model morgan_mlp --compare
    python scripts/predict.py --verify

The output is the control-adjusted response of a cell line, written as 20 principal-component
scores fitted on A549 + MCF7. It is a research output, not a treatment recommendation.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
DOSES = [10, 100, 1000, 10000]

MODEL_FILES = {
    "ridge": "ridge_model.joblib",
    "drug_dose_ridge": "drug_dose_ridge_model.joblib",
    "random_forest": "random_forest_model.joblib",
    "extra_trees": "extra_trees_model.joblib",
    "morgan_ridge": "morgan_ridge_model.joblib",
}
ALL_MODELS = list(MODEL_FILES) + ["morgan_mlp", "global_mean", "source_drug_dose_mean"]

SAVED_PREDICTIONS = {
    "ridge": "phase2_pred_ridge_k562.npy",
    "drug_dose_ridge": "phase2_pred_drug_dose_ridge_k562.npy",
    "random_forest": "phase2_pred_random_forest_k562.npy",
    "extra_trees": "phase2_pred_extra_trees_k562.npy",
    "morgan_ridge": "phase3_pred_morgan_ridge_k562.npy",
    "morgan_mlp": "phase3_pred_morgan_mlp_k562.npy",
}


class Predictor:
    def __init__(self):
        self.train_meta = pd.read_csv(DATA / "train_conditions.csv")
        self.test_meta = pd.read_csv(DATA / "k562_test_conditions.csv")
        self.y_train = np.load(DATA / "X_train_pca20.npy")
        self.y_test = np.load(DATA / "X_k562_pca20.npy")
        drugs = pd.read_csv(DATA / "drug_smiles_pubchem_validated.csv")["dataset_drug_name"].tolist()
        self.fingerprint_row = {name: i for i, name in enumerate(drugs)}
        self.fingerprints = np.load(DATA / "drug_morgan_fingerprints_2048.npy")
        self._models = {}

    def drug_names(self):
        return sorted(self.test_meta["product_name"].unique())

    def resolve_drug(self, text):
        names = self.drug_names()
        if text in names:
            return text
        hits = [n for n in names if text.lower() in n.lower()]
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise SystemExit(f"No drug matches '{text}'. Use --list-drugs to see all 188 names.")
        raise SystemExit("More than one drug matches '" + text + "':\n  " + "\n  ".join(hits))

    def _model(self, name):
        if name not in self._models:
            self._models[name] = joblib.load(MODELS / MODEL_FILES[name])
        return self._models[name]

    def _mlp_weights(self):
        if "mlp" not in self._models:
            path = MODELS / "morgan_mlp_weights.npz"
            if not path.exists():
                raise SystemExit("Run python scripts/export_mlp_weights.py first.")
            self._models["mlp"] = np.load(path)
        return self._models["mlp"]

    def _mlp_forward(self, features):
        w = self._mlp_weights()
        h = np.maximum(features @ w["net.0.weight"].T + w["net.0.bias"], 0)
        h = np.maximum(h @ w["net.3.weight"].T + w["net.3.bias"], 0)
        out = h @ w["net.6.weight"].T + w["net.6.bias"]
        return out * w["target_std"] + w["target_mean"]

    def predict(self, model, drugs, doses):
        drugs = list(drugs)
        doses = np.asarray(doses, dtype=float)
        log_dose = np.log10(doses)
        if model in ("ridge", "random_forest", "extra_trees"):
            frame = pd.DataFrame({"product_name": drugs, "dose": log_dose})
            return self._model(model).predict(frame)
        if model == "drug_dose_ridge":
            keys = [f"{d} | {x}" for d, x in zip(drugs, doses)]
            return self._model(model).predict(pd.DataFrame({"drug_dose_key": keys}))
        if model in ("morgan_ridge", "morgan_mlp"):
            fp = self.fingerprints[[self.fingerprint_row[d] for d in drugs]]
            features = np.hstack([fp, log_dose[:, None]]).astype(np.float32)
            if model == "morgan_ridge":
                return self._model(model).predict(features)
            return self._mlp_forward(features)
        if model == "global_mean":
            return np.tile(self.y_train.mean(axis=0), (len(drugs), 1))
        if model == "source_drug_dose_mean":
            table = self.train_meta[["product_name", "dose"]].copy()
            pc = [f"PC{i + 1}" for i in range(20)]
            table[pc] = self.y_train
            mean = table.groupby(["product_name", "dose"])[pc].mean()
            keys = pd.MultiIndex.from_arrays([drugs, doses])
            return mean.reindex(keys).to_numpy()
        raise SystemExit(f"Unknown model '{model}'. Choose from: {', '.join(ALL_MODELS)}")

    def measured_k562(self, drug, dose):
        mask = ((self.test_meta["product_name"] == drug) & (self.test_meta["dose"] == dose)).to_numpy()
        if not mask.any():
            return None
        return self.y_test[mask].mean(axis=0), int(mask.sum())


def verify(predictor):
    drugs = predictor.test_meta["product_name"].tolist()
    doses = predictor.test_meta["dose"].to_numpy()
    print(f"Re-predicting all {len(drugs)} K562 rows with every saved model\n")
    print(f"{'model':<18}{'max |difference| vs saved predictions':>42}")
    worst = 0.0
    for model, saved_name in SAVED_PREDICTIONS.items():
        new = predictor.predict(model, drugs, doses)
        saved = np.load(DATA / saved_name)
        diff = float(np.abs(new - saved).max())
        worst = max(worst, diff)
        print(f"{model:<18}{diff:>42.2e}")
    print("\nAll models reproduce the saved predictions." if worst < 1e-3 else "\nMISMATCH: check versions.")
    return 0 if worst < 1e-3 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drug", help="drug name (full or a unique part of it)")
    parser.add_argument("--dose", type=float, help="dose in nM: 10, 100, 1000 or 10000")
    parser.add_argument("--model", default="ridge", choices=ALL_MODELS)
    parser.add_argument("--compare", action="store_true", help="also show the measured K562 response")
    parser.add_argument("--list-drugs", action="store_true")
    parser.add_argument("--verify", action="store_true", help="check all models against saved predictions")
    args = parser.parse_args()

    predictor = Predictor()
    if args.list_drugs:
        print("\n".join(predictor.drug_names()))
        return 0
    if args.verify:
        return verify(predictor)
    if not args.drug or args.dose is None:
        parser.error("give --drug and --dose (or use --list-drugs / --verify)")
    if args.dose not in DOSES:
        parser.error("dose must be one of 10, 100, 1000, 10000 (nM)")

    drug = predictor.resolve_drug(args.drug)
    prediction = predictor.predict(args.model, [drug], [args.dose])[0]
    print(f"Model: {args.model}   Drug: {drug}   Dose: {args.dose:g} nM   Target: unseen K562 response (20 PC scores)\n")
    measured = predictor.measured_k562(drug, args.dose) if args.compare else None
    if measured is not None:
        truth, n_rep = measured
        print(f"{'PC':<6}{'predicted':>12}{'measured':>12}   (measured = mean of {n_rep} K562 replicate(s))")
        for i in range(20):
            print(f"PC{i + 1:<4}{prediction[i]:>12.3f}{truth[i]:>12.3f}")
        print(f"\nRMSE over the 20 PCs: {np.sqrt(np.mean((prediction - truth) ** 2)):.3f}")
    else:
        print(f"{'PC':<6}{'predicted':>12}")
        for i in range(20):
            print(f"PC{i + 1:<4}{prediction[i]:>12.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
