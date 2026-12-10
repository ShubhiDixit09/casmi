import ast
import base64
import json
import tempfile
import unittest
import zlib
from pathlib import Path

import build_sub_f as f


class BuildSubFTest(unittest.TestCase):
    def assemble(self, *args):
        options = f.arguments(["--slug", "krishnaanchal/casmi26-sub-f-test", *args])
        body, metadata = f.assemble(options)
        self.assertLess(len(body.encode()), 1_000_000)
        notebook = json.loads(body)
        code = [c["source"] for c in notebook["cells"] if c["cell_type"] == "code"]
        for cell in code:
            compile(ast.parse(cell), "cell", "exec")
        self.assertTrue(metadata["is_private"])
        self.assertFalse(metadata["enable_internet"])
        self.assertTrue(metadata["enable_gpu"])
        self.assertNotIn("id_no", metadata)
        return notebook["cells"], metadata

    def test_baseline_options(self):
        cells, meta = self.assemble()
        self.assertNotIn(f.EXTLIB, meta["dataset_sources"])
        self.assertNotIn(f.NP_TRAINER, meta["kernel_sources"])
        self.assertNotIn("def _vt_frnet_rerank", cells[49]["source"])
        self.assertIn("dtype=torch.float32", cells[39]["source"])

    def test_compressed_anchor_payload_is_byte_identical(self):
        cells, _ = self.assemble()
        base = json.loads((f.BASE / "notebook.ipynb").read_text(encoding="utf-8"))
        original = ast.parse(f.source(base["cells"][15]))
        assign = next(node for node in original.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "FROZEN_B64" for t in node.targets))
        packed = ast.parse(cells[15]["source"])
        decode = next(n for n in ast.walk(packed) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                      and n.func.value.id == "_pack64")
        self.assertEqual(zlib.decompress(base64.b64decode(ast.literal_eval(decode.args[0]))),
                         ast.literal_eval(assign.value).encode("ascii"))

    def test_strict_and_single_vt_model(self):
        cells, meta = self.assemble("--extlib2", "strict", "--fr325-models", "2", "--vt-frnet-models", "1")
        self.assertIn(f.EXTLIB, meta["dataset_sources"])
        self.assertIn(f.NP_TRAINER, meta["kernel_sources"])
        self.assertIn("NIST14|from NIST", cells[29]["source"])
        self.assertIn("n_nist_e2 <= 3000", cells[29]["source"])
        self.assertIn(repr((f.PUBLIC,)), cells[49]["source"])
        self.assertIn(repr((f.PUBLIC, f.NP)), cells[39]["source"])

    def test_cross_npf_and_e180x(self):
        cells, meta = self.assemble("--extlib2", "cross_adduct", "--use-npf", "1", "--e180x-version", "1.1",
                                    "--fr325-models", "2", "--vt-frnet-models", "2", "--attach-lotus", "1")
        self.assertIn(f.LOTUS, meta["dataset_sources"])
        self.assertIn("center * 12e-6", cells[29]["source"])
        self.assertIn("center * 15e-6", cells[29]["source"])
        self.assertIn("NIST14|from NIST", cells[29]["source"])
        self.assertIn("def npf_reorder", cells[47]["source"])
        self.assertIn('_EX_VERSION = "1.1.0"', cells[48]["source"])
        self.assertIn("n_models == len(_VT_FR_MODELS)", cells[50]["source"])

    def test_e180x_lotus_registry_without_backfill(self):
        cells, meta = self.assemble("--e180x-version", "1.1")
        self.assertIn(f.LOTUS, meta["dataset_sources"])
        self.assertIn("_SUBF_LOTUS_BACKFILL = False", cells[24]["source"])

    def test_third_checkpoint_requires_hash_and_uses_independent_stage_counts(self):
        with self.assertRaisesRegex(ValueError, "d160-sha256"):
            self.assemble("--vt-frnet-models", "3")
        dummy_sha = "a" * 64
        cells, meta = self.assemble("--fr325-models", "1", "--vt-frnet-models", "3", "--d160-sha256", dummy_sha)
        self.assertIn(f.NP_TRAINER, meta["kernel_sources"])
        self.assertIn(f.VT_TRAINER, meta["kernel_sources"])
        self.assertNotIn(dummy_sha, cells[39]["source"])
        self.assertIn(repr(("fr_model_vt_d160.pt", dummy_sha)), cells[49]["source"])

    def test_dry_run_writes_valid_files(self):
        with tempfile.TemporaryDirectory(dir=f.HERE.parent.parent / "work") as tmp:
            f.main(["--slug", "krishnaanchal/casmi26-sub-f-test", "--output", tmp, "--dry-run"])
            out = Path(tmp)
            self.assertEqual(json.loads((out / "notebook.ipynb").read_text())["nbformat"], 4)
            self.assertEqual(json.loads((out / "kernel-metadata.json").read_text())["code_file"], "notebook.ipynb")


if __name__ == "__main__":
    unittest.main()
