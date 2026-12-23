"""Score new cases with the saved final model.

    python src/wdbc/predict.py cases.csv              prints the scored table
    python src/wdbc/predict.py cases.csv scored.csv   writes it to a file

The input needs the 30 feature columns, under the tidy names of this project
or under the names of the raw file. Other columns are carried through.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

if __package__ in (None, ""):                         # so that this file also runs directly as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wdbc import config, data  # noqa: E402


def load_model(folder=config.RESULTS_MODELS):
    """The fitted pipeline and the facts saved with it (threshold, feature order, versions)."""
    model_file, facts_file = Path(folder) / "final_model.joblib", Path(folder) / "final_model.json"
    if not model_file.exists():
        raise FileNotFoundError("No saved model. Run python run_all.py first.")
    return joblib.load(model_file), json.loads(facts_file.read_text())


def score(cases, model=None, facts=None):
    """Add the probability of malignancy and the decision of the final rule to a table of cases."""
    if model is None or facts is None:
        model, facts = load_model()
    table = cases.rename(columns={name: data.tidy_name(name) for name in cases.columns if "_" in name})
    missing = [name for name in facts["features"] if name not in table.columns]
    if missing:
        raise ValueError(f"Feature columns missing from the input: {missing}")
    scored = cases.copy()
    scored["probability_malignant"] = model.predict_proba(table[facts["features"]])[:, 1]
    scored["flagged_as_malignant"] = scored["probability_malignant"] >= facts["threshold"]
    return scored


def main(arguments):
    if not arguments:
        raise SystemExit(__doc__)
    scored = score(pd.read_csv(arguments[0], index_col=False))
    if len(arguments) > 1:
        scored.to_csv(arguments[1], index=False)
        print(f"{len(scored)} cases scored, {int(scored['flagged_as_malignant'].sum())} flagged. Written to {arguments[1]}")
    else:
        print(scored[[c for c in scored.columns if c in ("ID", "id", "probability_malignant", "flagged_as_malignant")]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
