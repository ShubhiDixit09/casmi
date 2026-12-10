import sys
from pathlib import Path
sys.path.insert(0,'casmi26_gold/sub_s2_0512_stage2_reranker')
from stage2_physics_capture import add_raw_capture
for name in ('ice','gl'):
    src=Path(f'casmi26_gold/xray_0465/assets/{name}_runner.py').read_text()
    add_raw_capture(src)
    print(name, 'RAW_CAPTURE_COMPILE_PASS')
