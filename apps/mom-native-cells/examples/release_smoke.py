"""Exercise installed-wheel APIs and restore in a fresh process with real CUDA."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from minicells_native import MiniCells

MODEL = "linear-moe-hub/MoM-Gated-Deltanet-1.3B"
QUESTION = "Where is the observatory?"
BUDGET = 8


def receive(root, expected):
    with MiniCells.open(model=MODEL, dtype="fp16", storage=root / "receiver") as sdk:
        cell = sdk.import_cell(root / "observatory.zip")
        assert (cell.id, cell.revision, cell.state_hash) == (
            expected["id"], expected["revision"], expected["hash"]
        )
        result = sdk.query(QUESTION, [cell.id], update=False, max_new_tokens=BUDGET)
        assert result.selected_cell_ids == [cell.id] and not result.update_committed
        assert sdk.get_cell(cell.id).state_hash == cell.state_hash
        continued = sdk.write(cell.id, "The observatory opens before dawn.")
        assert continued.revision == cell.revision + 1 and continued.state_hash != cell.state_hash
        return dict(restored_revision=cell.revision, continued_revision=continued.revision,
                    output_tokens=result.diagnostics["output_token_ids"])


def run(root):
    with MiniCells.open(model=MODEL, dtype="fp16", storage=root / "sender") as sdk:
        a, b, distractor = [sdk.create_cell(name) for name in ("Observatory", "Transit", "Garden")]
        for cell, text in ((a, "The observatory is in Kyoto."),
                           (b, "The train departs at noon."), (distractor, "The garden has four trees.")):
            sdk.write(cell.id, text)
        before = {cell.id: cell.state_hash for cell in sdk.list_cells()}
        single = sdk.query(QUESTION, [a.id], update=False, max_new_tokens=BUDGET)
        joint = sdk.query(QUESTION, [a.id, b.id], update=False, max_new_tokens=BUDGET)
        automatic = sdk.query(QUESTION, cells="auto", update=False, max_new_tokens=BUDGET)
        assert single.selected_cell_ids == [a.id]
        assert set(joint.selected_cell_ids) == {a.id, b.id}
        assert set(automatic.candidate_cell_ids) == set(before)
        assert len(automatic.selected_cell_ids) == 2 and set(automatic.selected_cell_ids) <= set(before)
        assert before == {cell.id: cell.state_hash for cell in sdk.list_cells()}
        sdk.export_cell(a.id, root / "observatory.zip")
        cell = sdk.get_cell(a.id)
        identity = dict(id=cell.id, revision=cell.revision, hash=cell.state_hash)
        model = sdk.model_info
    child = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--receive",
                            str(root), json.dumps(identity)], check=True, capture_output=True,
                           text=True, timeout=600)
    return dict(status="PASS", model=model, selected_automatically=automatic.selected_cell_ids,
                live_tokens=single.diagnostics["output_token_ids"], receiver=json.loads(child.stdout.strip().splitlines()[-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receive", nargs=2, metavar=("DIRECTORY", "IDENTITY"))
    args = parser.parse_args()
    if args.receive:
        result = receive(Path(args.receive[0]), json.loads(args.receive[1]))
    else:
        with TemporaryDirectory() as directory:
            result = run(Path(directory))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
