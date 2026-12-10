"""Compare both full spectrum paths before any benchmark push."""
import argparse
import sys
from pathlib import Path

import numpy as np

from fiora_torch import FioraSpectrumPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    ref = FioraSpectrumPredictor(args.models, native_ops=False)
    test = FioraSpectrumPredictor(args.models, native_ops=True)
    for name, smiles in (
        ("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
        ("salicylic acid", "O=C(O)c1ccccc1O"),
    ):
        for adduct in ("[M+H]+", "[M-H]-"):
            mz_a, it_a = ref.predict(smiles, adduct, 20.)
            mz_b, it_b = test.predict(smiles, adduct, 20.)
            assert mz_a.shape == mz_b.shape, (name, adduct)
            delta = max(np.max(np.abs(mz_a-mz_b)), np.max(np.abs(it_a-it_b)))
            assert delta < 1e-5, (name, adduct, delta)
            print(f"{name} {adduct} 20 eV: {len(mz_a)} peaks, max abs diff {delta:.9g}")


if __name__ == "__main__":
    main()
