"""Copy rank-one ColabFold pairs into ./train_data."""
import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path, help="VLAmY just_vl_domain directory")
source = parser.parse_args().source
destination = Path("train_data")
if destination.exists():
    parser.exit(1, "train_data already exists. Move it before preparing new data.\n")

with TemporaryDirectory(dir=".") as temp:
    staging = Path(temp) / "train_data"
    for label in ("amyloid", "non_amyloid"):
        folder = source / label
        pairs = {}
        for rank in ("001", "1"):
            for scores in folder.glob(f"*_scores_rank_{rank}_*.json"):
                protein, suffix = scores.name.rsplit("_scores_rank_", 1)
                pdb = folder / f"{protein}_unrelaxed_rank_{suffix[:-5]}.pdb"
                if protein in pairs or not pdb.is_file():
                    raise ValueError(f"Missing or ambiguous rank-one pair for {scores}")
                pairs[protein] = (scores, pdb)
        if not pairs:
            raise ValueError(f"No rank-one pairs in {folder}")

        # The author's loader matches PDBs by prefix.
        pdb_names = sorted(pdb.name for _, pdb in pairs.values())
        target = staging / label
        target.mkdir(parents=True)
        for protein, files in pairs.items():
            if sum(name.startswith(protein) for name in pdb_names) != 1:
                raise ValueError(f"Ambiguous PDB prefix: {protein}")
            for file in files:
                copyfile(file, target / file.name)
        print(f"{label}: {len(pairs)} pairs")
    staging.rename(destination)
