from minicells import MiniCells


def main():
    with MiniCells.open(storage="./example-language") as mc:
        cell = mc.cells.create("notes")
        result = mc.query("The archive is now open on Tuesdays. Please acknowledge.",
                          cells=[cell.id])
        print(result.text, result.cell_revisions_after)
        read = mc.query("On which day is the archive open?", cells=[cell.id], update=False)
        print(read.text, read.finish_reason)


if __name__ == "__main__":
    main()
