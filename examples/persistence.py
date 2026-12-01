from pathlib import Path
from tempfile import TemporaryDirectory

from minicells import MiniCells


def main():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        with MiniCells.open(storage=root / "author") as mc:
            cell = mc.cells.create("release")
            mc.cells.write(cell.id, "The next review is on Friday.")
            artifact = mc.cells.export(cell.id, root / "release.cell.zip")
        with MiniCells.open(storage=root / "reader") as mc:
            restored = mc.cells.import_cell(artifact)
            print(restored.revision, restored.state_hash)
            print(mc.query("When is the next review?", cells=[restored.id], update=False).text)


if __name__ == "__main__":
    main()
