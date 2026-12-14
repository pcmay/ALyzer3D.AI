"""Evaluate one seed using the author's Youden script."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from pprint import pformat

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("models", type=Path, help="e.g. saved_models/seed_42")
parser.add_argument("--test-data", type=Path, default=Path.home() /
                    "ML Research/Data/ALAmyloidosis_VLdomainData/full_data/"
                    "structured_colabfold_outputs/Morgan_Testset/just_vl_domain")
args = parser.parse_args()
seed = int(args.models.name.removeprefix("seed_"))
for pattern in ("amyloid_champion_fold_{}.keras", "scalar_scaler_fold_{}.joblib"):
    expected = {pattern.format(i) for i in range(1, 7)}
    if {p.name for p in args.models.glob("*" + Path(pattern).suffix)} != expected:
        parser.error(f"Expected six matching fold files in {args.models}: {pattern}")

spec = spec_from_file_location("author_eval", Path("Scripts") / "AUC_PRAUC with Youden.py")
author = module_from_spec(spec)
spec.loader.exec_module(author)
author.MODEL_DIR = str(args.models)
author.TEST_DATA_DIR = str(args.test_data)
author.SEED_NUM = seed
result = {}

# Capture the exact ensemble scores passed to the author's ROC calculation.
def record_roc(labels, scores):
    fpr, tpr, thresholds = original_roc(labels, scores)
    threshold = float(thresholds[np.argmax(tpr - fpr)])
    positive = scores >= threshold
    result.update(seed=seed, samples=len(labels),
                  roc_auc=float(author.roc_auc_score(labels, scores)),
                  average_precision=float(author.average_precision_score(labels, scores)),
                  youden_threshold=threshold, accuracy=float(np.mean(positive == labels)),
                  sensitivity=float(positive[labels == 1].mean()),
                  specificity=float((~positive[labels == 0]).mean()))
    return fpr, tpr, thresholds

# The author normally prints fold failures and continues with a partial ensemble.
def report(*args, **kwargs):
    if args and str(args[0]).startswith("Error with model "):
        raise RuntimeError(args[0])
    print(*args, **kwargs)

original_roc = author.roc_curve
author.roc_curve = record_roc
author.print = report
author.main()
if not result:
    raise RuntimeError("No ensemble predictions produced")
output = Path("outputs") / f"seed_{seed}.py"
output.parent.mkdir(exist_ok=True)
output.write_text("result = " + pformat(result, sort_dicts=False) + "\n")
print(output, result)
