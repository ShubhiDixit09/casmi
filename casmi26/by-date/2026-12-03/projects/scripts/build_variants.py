import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "base_0509"
SPECS = (
    (49, "sub_c2_vt_frnet", "casmi26-sub-c2-vt-frnet-cpu", "CASMI26 Sub C2 VT FRNet CPU", None),
    (29, "sub_d_extlib2", "casmi26-sub-d-extlib2-clean", "CASMI26 Sub D Extlib2 Clean", "nakhun/casmi26-extlib2"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def pack_pinned_source(cell):
    source = "".join(cell["source"])
    module = ast.parse(source)
    assignment = next(
        node for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "FROZEN_B64" for target in node.targets)
    )
    original = ast.literal_eval(assignment.value).encode("ascii")
    packed = base64.b64encode(zlib.compress(original, level=9)).decode("ascii")
    assert zlib.decompress(base64.b64decode(packed)) == original
    digest = hashlib.sha256(original).hexdigest()
    lines = source.splitlines(keepends=True)
    lines[assignment.lineno - 1:assignment.end_lineno] = [
        "import base64 as _pinned_b64, hashlib as _pinned_hash, zlib as _pinned_zlib\n",
        f"FROZEN_B64 = _pinned_zlib.decompress(_pinned_b64.b64decode({packed!r})).decode('ascii')\n",
        f"assert _pinned_hash.sha256(FROZEN_B64.encode('ascii')).hexdigest() == {digest!r}\n",
        "del _pinned_b64, _pinned_hash, _pinned_zlib\n",
    ]
    cell["source"] = "".join(lines)
    ast.parse(cell["source"], filename="pinned-source")


for index, folder, slug, title, dataset in SPECS:
    notebook = read_json(BASE / "notebook.ipynb")
    metadata = read_json(BASE / "kernel-metadata.json")
    modified = (ROOT / "scripts" / f"cell-{index}.py").read_text(encoding="utf-8")
    ast.parse(modified, filename=f"{folder}:cell-{index}")
    notebook["cells"][index]["source"] = modified
    pack_pinned_source(notebook["cells"][15])
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
            cell.get("metadata", {}).pop("papermill", None)
    metadata.update(id=f"krishnaanchal/{slug}", title=title, is_private=True)
    metadata.pop("id_no", None)
    if dataset:
        metadata["dataset_sources"].append(dataset)
    assert len(json.dumps(notebook).encode("utf-8")) < 1_000_000
    destination = ROOT / folder
    write_json(destination / metadata["code_file"], notebook)
    write_json(destination / "kernel-metadata.json", metadata)
    assert read_json(destination / metadata["code_file"]) == notebook
    assert read_json(destination / "kernel-metadata.json") == metadata
    print(f"{folder}: modified cell AST and both JSON files verified")
