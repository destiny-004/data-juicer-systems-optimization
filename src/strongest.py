"""Compare two manually ordered LPT baselines and FTQ with identical CPU budgets."""

import argparse
import shutil
import tempfile
from pathlib import Path

from review import FILTERS, ROOT, build, cpu_budget, load, process_comparison
from workload import dump, sha256


def main(root, repeats):
    root.mkdir(parents=True)
    cpus = cpu_budget(8)
    inputs = {case: build(case, 4) for case in FILTERS}
    for case, path in inputs.items():
        shutil.copy2(path, root / (case + ".json"))
        for asset in load(path)["assets"].values():
            if sha256(Path(asset["path"])) != asset["sha256"]:
                raise ValueError(asset["path"])
    modes = {
        key: (key, False) for key in ("manual-native-lpt", "manual-pipe-lpt", "FTQ")
    }
    dump(
        root / "design.json",
        dict(
            cpus=cpus,
            workers=6,
            threads=[1, 1, 2],
            monitor=False,
            variants=list(modes),
            repeats=repeats,
            seed=27183,
            parts=["strongest"],
        ),
    )
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="strongest-", dir=runs) as scratch:
        process_comparison(
            root / "strongest", Path(scratch), inputs, cpus, repeats, 27183, modes
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeat count must be positive")
    main(args.evidence.resolve(), args.repeats)
