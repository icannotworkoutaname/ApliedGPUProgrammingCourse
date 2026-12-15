"""Transfer the local CUDA source and retrieve results via the saved Colab notebook."""

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import zipfile


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "a4_Q1.ipynb"
SOURCE = ROOT / "q1_picture.cu"
RESULTS = ROOT / "results"


def save(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def sync():
    original = NOTEBOOK.read_bytes()
    notebook = json.loads(original)
    cells = {cell.get("id"): cell for cell in notebook["cells"]}
    source = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(source).hexdigest()

    # VS Code sends cell code to Colab, but cannot mount this local directory.
    # Update only the two transfer lines when the companion source changes.
    stage = cells["source"]["source"]
    if f'source_sha = "{digest}"\n' not in stage:
        packed = base64.b64encode(gzip.compress(source, mtime=0)).decode("ascii")
        for key, value in (("source_sha", digest), ("packed", packed)):
            index = next(i for i, line in enumerate(stage) if line.startswith(key + " = "))
            stage[index] = f'{key} = "{value}"\n'
        if NOTEBOOK.read_bytes() != original:
            raise OSError("Notebook changed during source update")
        save(NOTEBOOK, (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode())
        print("Updated the Colab copy of q1_picture.cu. Run all cells.", flush=True)
        return False

    run = cells["run"]
    if run.get("execution_count") is None or any(o["output_type"] == "error" for o in run["outputs"]):
        return False
    for output in run["outputs"]:
        html = "".join(output.get("data", {}).get("text/html", ""))
        match = re.search(r'data:application/zip;base64,([A-Za-z0-9+/=]+)', html)
        if match:
            break
    else:
        return False

    # Read both fixed names and check their CRCs before replacing local results.
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(match[1], validate=True))) as bundle:
        counts = bundle.read("warp_counts.csv")
        log = bundle.read("verification.txt")
    if f"Source SHA-256: {digest}" not in log.decode().splitlines() or b"PASS:" not in log:
        return False
    RESULTS.mkdir(exist_ok=True)
    save(RESULTS / "warp_counts.csv", counts)
    save(RESULTS / "verification.txt", log)
    print("Q1 results saved to", RESULTS, flush=True)
    return True


def watch(stop):
    last = None
    while not stop():
        try:
            stamp = (SOURCE.stat().st_mtime_ns, NOTEBOOK.stat().st_mtime_ns)
            if stamp != last:
                sync()
                last = stamp
        except (OSError, KeyError, ValueError, zipfile.BadZipFile, StopIteration) as error:
            print("Waiting for a complete save:", error, file=sys.stderr, flush=True)
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--editor-pid", type=int, help="Stop with this Windows editor session")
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
    elif not sync():
        print("Run all Q1 cells on Colab and save the notebook to sync results.")
