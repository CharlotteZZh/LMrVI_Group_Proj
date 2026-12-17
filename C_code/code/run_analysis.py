"""Run the Aim 3 evaluation from the supplied project results and H5AD files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
A_FILES = [
    "split_main.csv",
    "split_synth.csv",
    "split_null.csv",
    "umap_main.csv",
    "de_genes_main.csv",
]
B_FILES = [
    "lmrvi_split_main.csv",
    "lmrvi_split_synth.csv",
    "lmrvi_split_null.csv",
    "lmrvi_c0_split_synth.csv",
    "lmrvi_c0_split_null.csv",
    "lmrvi_test_predictions.csv.gz",
]


def checksum(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def run(data, project, normalization="cell_mean"):
    tables = project / "results" / "tables"
    manifest = {}
    for folder, names in [("inputs_A", A_FILES), ("inputs_B", B_FILES)]:
        target = ROOT / folder
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            source = tables / name
            if not source.is_file():
                raise FileNotFoundError(source)
            shutil.copy2(source, target / name)
            manifest[f"{folder}/{name}"] = checksum(source)
    for name in ["main", "synth", "null", "synth_half"]:
        manifest[f"data/{name}.h5ad"] = checksum(data / f"{name}.h5ad")

    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "tables" / "run_inputs.json").write_text(
        json.dumps(
            {
                "project": str(project.resolve()),
                "data": str(data.resolve()),
                "normalization": normalization,
                "sha256": manifest,
            },
            indent=2,
        )
    )
    commands = [
        [
            "evaluate.py",
            "--data",
            str(data),
            "--results",
            str(ROOT / "inputs_A"),
            "--out",
            str(ROOT),
            "--normalization",
            normalization,
        ],
        [
            "complete_c.py",
            "--data",
            str(data),
            "--a",
            str(ROOT / "inputs_A"),
            "--b",
            str(ROOT / "inputs_B"),
        ],
        [
            "score_heldout.py",
            "--data",
            str(data),
            "--predictions",
            str(ROOT / "inputs_B" / "lmrvi_test_predictions.csv.gz"),
        ],
    ]
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    for script, *arguments in commands:
        subprocess.run(
            [sys.executable, str(ROOT / "code" / script), *arguments],
            env=env,
            check=True,
        )
    (ROOT / "figures" / "benchmark.png").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument(
        "--normalization", choices=["cell_mean", "pooled_counts"], default="cell_mean"
    )
    args = parser.parse_args()
    run(args.data, args.project, args.normalization)
