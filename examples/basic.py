from minicells import MiniCells


def main():
    with MiniCells.open(storage="./example-basic") as mc:
        cell = mc.cells.create("Atlas")
        mc.cells.write(cell.id, "The Atlas runtime is written in Rust.")
        print(mc.query("What language does Atlas use?", cells=[cell.id], update=False).text)


if __name__ == "__main__":
    main()
