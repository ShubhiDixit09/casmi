# M76 staging status

The exact local arm cells are in arm_sources.json with per-cell SHA256s. The K0 frozen blob matched the required SHA256. The scorecard implements the fixed bucket counts, paired intervals, lead changes, flip CSV and calibration order. It requires a pinned canonicalization callback and verified replay outputs.

A strict historical replay needs a pre-VT snapshot with two VT branches. K2 evaluates negative FIORA inside the VT runner before merge, and also runs a tail pass. Applying FIORA only after cached K0 VT omits the earlier candidate-selection changes. Share the frozen upstream computation, retain the pre-VT artifacts, and cache K0 VT and FIORA-enabled VT separately.

The live input adapter still needs an audited 750-identity exclusion through Engine 1 spectral caches, Engine 2, ExtLib and vt_pid parent sources, while preserving the unmasked seen controls. A supplied CASMI_TEST_PATH alone does not do this. The frozen competition resolver and runner subprocesses also use COMP/test.parquet and COMP/train.parquet. Exercise those paths against a verified synthetic competition directory on Kaggle before claiming zero overlap. Derive final observed bucket membership from the real K0 evidence and same-formula candidate groups; reject any panel with a count mismatch.

CPU preflight and GPU notebook save are on hold until these execution adapters exist. Hold P1 and P2 smokes until calibration.
