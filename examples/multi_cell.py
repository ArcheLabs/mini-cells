from minicells import MiniCells


def main():
    with MiniCells.open(storage="./example-multi") as mc:
        profile = mc.cells.create("profile")
        project = mc.cells.create("project")
        mc.cells.write(profile.id, "Mira is the lead engineer of Atlas.")
        mc.cells.write(project.id, "Atlas is a streaming service written in Rust.")
        question = "What language does Mira's project use?"
        for cells in ([profile.id, project.id], "auto", []):
            reply = mc.query(question, cells=cells, update=False)
            print(reply.selected_cell_ids, reply.text, reply.finish_reason)


if __name__ == "__main__":
    main()
