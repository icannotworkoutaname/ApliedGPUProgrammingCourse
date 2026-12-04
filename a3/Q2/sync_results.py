"""Copy the result bundle from the saved Colab notebook into the local results folder."""

import argparse
import base64
import json
import re
import sys
import time
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


NOTEBOOK = Path(__file__).with_name("hw3_Q2.ipynb")
FILES = ("timings.csv", "kernel_medians.csv", "cpu_gpu_times.png", "ncu.txt", "profile_metrics.csv")


def sync(notebook):
    cells = json.loads(notebook.read_bytes())["cells"]
    cell = next((cell for cell in cells if cell.get("id") == "export-q2-results"), {})
    for output in cell.get("outputs", []):
        html = "".join(output.get("data", {}).get("text/html", ""))
        match = re.search(r'href="data:application/zip;base64,([A-Za-z0-9+/=]+)"', html)
        if match:
            break
    else:
        return False

    with ZipFile(BytesIO(base64.b64decode(match[1], validate=True))) as bundle:
        # Read all five known files and verify their ZIP checksums before updating anything.
        contents = {name: bundle.read(name) for name in FILES}

    folder = notebook.parent / "results"
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder) as staging:
        for name, data in contents.items():
            target = folder / name
            if not target.is_file() or target.read_bytes() != data:
                (Path(staging) / name).write_bytes(data)
        for pending in Path(staging).iterdir():
            pending.replace(folder / pending.name)
    return True


def watch(stop):
    last_save = None
    last_error = None
    while not stop():
        try:
            stat = NOTEBOOK.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            if stamp != last_save:
                if sync(NOTEBOOK):
                    print("Q2 results saved to", NOTEBOOK.parent / "results", flush=True)
                last_save = stamp
            last_error = None
        except (OSError, ValueError, BadZipFile, KeyError) as error:
            if str(error) != last_error:
                print("Waiting for a complete notebook save:", error, file=sys.stderr, flush=True)
                last_error = str(error)
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="sync after each notebook save")
    parser.add_argument("--editor-pid", type=int, help="stop with this Windows editor session")
    args = parser.parse_args()
    if args.watch and args.editor_pid:
        import _winapi

        editor = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, args.editor_pid)
        try:
            watch(lambda: _winapi.WaitForSingleObject(editor, 0) != _winapi.WAIT_TIMEOUT)
        finally:
            _winapi.CloseHandle(editor)
    elif args.watch:
        watch(lambda: False)
    elif sync(NOTEBOOK):
        print("Q2 results saved to", NOTEBOOK.parent / "results")
    else:
        sys.exit("Run the notebook's export cell and save the notebook first.")
