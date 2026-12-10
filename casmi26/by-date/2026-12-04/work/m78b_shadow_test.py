import sys,tempfile,glob
from pathlib import Path
sys.path.insert(0,'casmi26_gold/m76_live_k0_backtest')
from shadow_input import make_shadow, verify_discovery
with tempfile.TemporaryDirectory() as root:
 root=Path(root); original=root/'inputs'; shadow=root/'shadow'
 comp=original/'competitions'/'enveda'; comp.mkdir(parents=True)
 (comp/'train.parquet').write_bytes(b'original')
 (comp/'test.parquet').write_bytes(b'test')
 assets=original/'datasets'/'metric'/'rdkit';assets.mkdir(parents=True)
 asset=assets/'rdkit.whl';asset.write_bytes(b'asset')
 masked=root/'masked.parquet';masked.write_bytes(b'masked')
 make_shadow(original,shadow,{'competitions/enveda/train.parquet':masked})
 assert (shadow/'competitions/enveda/train.parquet').read_bytes()==b'masked'
 assert (shadow/'competitions/enveda/test.parquet').read_bytes()==b'test'
 assert any(glob.glob(str(shadow/'**'/'rdkit.whl'),recursive=True))
 try:verify_discovery(shadow,{'rdkit.whl':asset})
 except FileNotFoundError:print('M76_SHADOW_OVERRIDE_PASS; PATHLIB_RECURSIVE_SYMLINK_BLOCK_CONFIRMED')
 else:raise ValueError('Expected pathlib not to descend directory symlinks')
