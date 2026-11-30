"""Write three MoM Cells and read their collection in a fresh Python process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from minicells_native import MiniCells


FACTS = {
    "people": "Alice is a software engineer. Alice uses Python.",
    "project-x": "Project X is written in Rust. It performs distributed computation.",
    "project-y": "Project Y is written in Go. It provides network infrastructure.",
}
QUESTIONS = (
    ("What language does Alice use?", ("people",)),
    ("What language is Project X written in?", ("project-x",)),
    ("What language is Project Y written in?", ("project-y",)),
    ("Compare the implementation languages of Project X and Project Y.", ("project-x", "project-y")),
)


def query_examples(runtime, ids):
    for question, names in QUESTIONS:
        result = runtime.query(question, cell_ids=[ids[name] for name in names], max_new_tokens=40)
        print(json.dumps(dict(question=question, response=result.response, fusion=result.fusion_mode,
                              used=result.selected_cells, revisions=result.cell_revisions), ensure_ascii=False))
    auto = runtime.query(QUESTIONS[-1][0], max_new_tokens=40)
    print(json.dumps(dict(mode=auto.selection_mode, scores=auto.cell_scores, used=auto.selected_cells,
                          reason=auto.fallback_reason, response=auto.response), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--phase", choices=("write", "restore"))
    args = parser.parse_args()
    root = args.directory.resolve()
    if not args.phase:
        root.mkdir(parents=True, exist_ok=False)
        for phase in ("write", "restore"):
            command = [sys.executable, __file__, str(root), "--phase", phase]
            if args.calibration:
                command.extend(("--calibration", str(args.calibration.resolve())))
            subprocess.run(command, check=True)
        return
    with MiniCells.load(storage=root / args.phase, calibration=args.calibration) as runtime:
        if args.phase == "write":
            cells = [runtime.write(runtime.create_cell(name).id, text) for name, text in FACTS.items()]
            runtime.export_bundle(root / "cells.bundle")
            (root / "hashes.json").write_text(json.dumps({cell.id: cell.state_hash for cell in cells}))
        else:
            cells = runtime.import_bundle(root / "cells.bundle")
            expected = json.loads((root / "hashes.json").read_text())
            if {cell.id: cell.state_hash for cell in cells} != expected:
                raise RuntimeError("The portable states did not match their saved hashes")
        query_examples(runtime, {cell.name: cell.id for cell in cells})


if __name__ == "__main__":
    main()
