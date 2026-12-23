"""Build the five lab notebooks from their plain-text sources and execute them.

Each notebook is kept as a Python file in notebooks/source, with cells marked
by "# %%" (code) and "# %% [markdown]" (text). That format is easy to read and
to review in version control. This script turns each source into an .ipynb
file, runs it from top to bottom and saves it with its outputs.

    python notebooks/execute_notebooks.py            build and run all five
    python notebooks/execute_notebooks.py lab3       only notebooks whose name contains "lab3"
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
TIMEOUT_SECONDS = 1800


def to_notebook(text):
    """Split a percent-format source into notebook cells."""
    cells, kind, lines = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(lines).strip("\n")
        if kind == "markdown":
            # Markdown lines are stored as comments in the source file.
            body = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.split("\n"))
            cells.append(nbformat.v4.new_markdown_cell(body))
        elif body:
            cells.append(nbformat.v4.new_code_cell(body))

    for line in text.split("\n"):
        if line.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        else:
            lines.append(line)
    flush()
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return notebook


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""
    for source in sorted(SOURCE.glob("lab*.py")):
        if pattern not in source.name:
            continue
        start = time.time()
        notebook = to_notebook(source.read_text())
        NotebookClient(notebook, timeout=TIMEOUT_SECONDS, kernel_name="python3",
                       resources={"metadata": {"path": str(HERE)}}).execute()
        target = HERE / f"{source.stem}.ipynb"
        nbformat.write(notebook, target)
        print(f"{target.name:<40} {len(notebook.cells):3d} cells  {time.time() - start:6.1f} s")


if __name__ == "__main__":
    main()
