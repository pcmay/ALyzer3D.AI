"""Run the author's six-fold training with the supplied seed."""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("seed", type=int)
seed = parser.parse_args().seed
sys.path.insert(0, str(Path.cwd() / "Scripts"))
import paper_model_training as author

for label in ("amyloid", "non_amyloid"):
    if not any((Path("train_data") / label).glob("*.json")):
        parser.error("Prepare train_data first using prepare_data.py")

author.DATA_DIR = "train_data"
author.SAVE_DIR = f"saved_models/seed_{seed}"
Path(author.SAVE_DIR).mkdir(parents=True, exist_ok=False)
author.main(seed=seed)
