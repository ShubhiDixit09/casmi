"""Build a private SimNP variant of the pinned CASMI 0.509 notebook."""

import argparse
import ast
import base64
import gzip
import hashlib
import json
import math
import re
from pathlib import Path


BUDGET = 1_000_000
DEFAULT_BASE = Path(__file__).resolve().parents[1] / 'base_0509'
RUNTIME_HELPER = '/kaggle/working/_simnp_bank.py'
BANK_FACTORY = f"__import__('runpy').run_path({RUNTIME_HELPER!r})['make_bank']"


def source(cell):
    return ''.join(cell['source'])


def cell_with(cells, marker):
    found = [c for c in cells if c['cell_type'] == 'code' and marker in source(c)]
    if len(found) != 1:
        raise ValueError(f'Expected one cell containing {marker!r}; found {len(found)}')
    return found[0]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected one occurrence of {old[:100]!r}')
    return text.replace(old, new, 1)


def assignment(text, name):
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
    raise ValueError(f'Missing {name} assignment')


def replace_value(text, name, value):
    old = ast.get_source_segment(text, assignment(text, name))
    return replace_once(text, old, repr(value))


def weighted_source(weight):
    return f'''import math
import os

SIMNP_WEIGHT = {weight!r}
TOTAL = 1.5


def weights(n):
    share = (TOTAL - SIMNP_WEIGHT) / n
    base = [share] * (n - 1)
    base.append(TOTAL - math.fsum([*base, SIMNP_WEIGHT]))
    result = [*base, SIMNP_WEIGHT]
    assert math.fsum(result) == TOTAL, result
    return result


def combine(values, coefficients):
    return sum(value * coef for value, coef in zip(values, coefficients)) / TOTAL


def make_bank(fpnet, paths, device='cuda'):
    path = os.environ.get('CASMI_SIMNP_CHECKPOINT')
    if not path:
        return fpnet.ModelBank(paths, device=device)
    import numpy as np
    import torch

    class WeightedBank(fpnet.ModelBank):
        @torch.no_grad()
        def logits_el(self, items, bs=64):
            if not items:
                return super().logits_el(items, bs)
            logits, elements = [], []
            for start in range(0, len(items), bs):
                args = fpnet.collate(items[start:start + bs], self.device)
                with torch.autocast('cuda', dtype=self.dtype, enabled=self.device == 'cuda'):
                    outputs = [model(*args) for model in self.models]
                logits.append(combine([z.float() for z, _ in outputs], coefficients).cpu().numpy())
                elements.append(combine([el.float() for _, el in outputs], coefficients).cpu().numpy())
            return np.concatenate(logits), np.concatenate(elements)

    coefficients = weights(len(paths))
    return WeightedBank([*paths, path], device=device)
'''


def runtime_setup(args):
    kernel = args.fpnet_kernel.split('/')[-1]
    return f'''import hashlib
import os
from pathlib import Path

os.environ.pop('CASMI_SIMNP_CHECKPOINT', None)
_simnp_root = Path('/kaggle/input')
_simnp_candidates = sorted(p for p in _simnp_root.rglob({args.fpnet_file!r}) if {kernel!r} in p.parts)
_simnp_verified = None
for _simnp_file in _simnp_candidates:
    with _simnp_file.open('rb') as _simnp_stream:
        if hashlib.file_digest(_simnp_stream, 'sha256').hexdigest() == {args.fpnet_sha256.lower()!r}:
            _simnp_verified = _simnp_file
            break
if _simnp_verified is None:
    _simnp_error = 'SimNP checkpoint missing or SHA256 mismatch in {args.fpnet_kernel}'
    if os.environ.get('KAGGLE_IS_COMPETITION_RERUN', '').lower() not in ('1', 'true', 'yes'):
        raise RuntimeError(_simnp_error)
    print('[simnp] warning:', _simnp_error, flush=True)
else:
    os.environ['CASMI_SIMNP_CHECKPOINT'] = str(_simnp_verified)
    print('[simnp] checkpoint SHA256 verified', flush=True)
Path({RUNTIME_HELPER!r}).write_text({weighted_source(args.fpnet_weight)!r}, encoding='utf-8')
'''


def patch_frozen(frozen):
    code = frozen['cells']
    engine = cell_with(code, "bank = fpnet.ModelBank([_FULL[0]")
    engine['source'] = replace_once(
        source(engine),
        "fpnet.ModelBank([_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)",
        f"{BANK_FACTORY}(fpnet, [_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)",
    )
    pubchem = cell_with(code, "write(CORE + V17_PATCH)")
    text = source(pubchem)
    runner = ast.literal_eval(assignment(text, 'RUNNER'))
    runner = replace_once(runner, 'fpnet.ModelBank(models + [fold0], device=dev)',
                          f'{BANK_FACTORY}(fpnet, models + [fold0], device=dev)')
    ast.parse(runner)
    pubchem['source'] = replace_value(text, 'RUNNER', runner)
    verify_cells(code)


def patch_vt(cells, channel, extra):
    cell = cell_with(cells, 'def _vt_overlay(is_rerun):')
    text = source(cell)
    if channel:
        files = ast.literal_eval(assignment(text, '_VT_FILES'))
        runner = base64.b64decode(files['vt_runner.py']).decode()
        runner = replace_once(runner,'fpnet.ModelBank(models + [FOLD0], device=dev)',
                              f'{BANK_FACTORY}(fpnet, models + [FOLD0], device=dev)')
        ast.parse(runner)
        files['vt_runner.py'] = base64.b64encode(runner.encode()).decode()
        text = replace_value(text, '_VT_FILES', files)
    if extra:
        cfg = ast.literal_eval(assignment(text, 'VT_CFG'))
        cfg['EXTRA'] = [['coco_mass.npy','coco_lp.npy']]
        text = replace_value(text, 'VT_CFG', cfg)
    text += '''

if not _vt_rerun:
    _smoke_submission = pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
    _smoke_sample = pd.read_csv(_vt_find('sample_submission.csv'), dtype=str, keep_default_na=False)
    assert list(_smoke_submission.columns) == ['molecule_id', 'smiles']
    assert len(_smoke_submission) == 400 and _smoke_submission.molecule_id.is_unique
    assert _smoke_submission.molecule_id.tolist() == _smoke_sample.molecule_id.tolist()
    assert all(1 <= len(s.split(';')) <= 25 and all(s.split(';')) for s in _smoke_submission.smiles)
    print('[submission-smoke] rows=400 sample_order_match=True', flush=True)
'''
    cell['source'] = text


def verify_cells(cells):
    for i, cell in enumerate(cells):
        if cell['cell_type'] == 'code':
            compile(source(cell), f'<notebook cell {i}>', 'exec')


def build(args):
    base = args.base.resolve()
    dest = (args.output or base.parent / args.slug.split('/')[-1]).resolve()
    if dest == base:
        raise ValueError('Output may not overwrite the baseline folder')
    meta = json.loads((base/'kernel-metadata.json').read_bytes())
    nb = json.loads((base/meta['code_file']).read_bytes())
    cells = nb['cells']
    contract = cell_with(cells,'FROZEN_SHA256 = ')
    frozen_source = source(contract)
    original = base64.b64decode(ast.literal_eval(assignment(frozen_source,'FROZEN_B64')),validate=True)
    old_sha = ast.literal_eval(assignment(frozen_source,'FROZEN_SHA256'))
    assert hashlib.sha256(original).hexdigest() == old_sha
    frozen = json.loads(original)
    raw = original
    if args.apply_channels in ('all','core_only'):
        patch_frozen(frozen)
        raw = json.dumps(frozen, ensure_ascii=False,separators=(',',':')).encode()
    encoded = base64.b64encode(gzip.compress(raw,compresslevel=9,mtime=0)).decode()
    assert gzip.decompress(base64.b64decode(encoded,validate=True)) == raw
    sha = hashlib.sha256(raw).hexdigest()
    contract['source'] = replace_value(replace_value(frozen_source,'FROZEN_B64',encoded),'FROZEN_SHA256',sha)
    materialize = cell_with(cells,'FROZEN.write_bytes(base64.b64decode(FROZEN_B64))')
    materialize['source'] = replace_once(source(materialize),
        'FROZEN.write_bytes(base64.b64decode(FROZEN_B64))',
        "FROZEN.write_bytes(__import__('gzip').decompress(base64.b64decode(FROZEN_B64)))")
    casmi = nb.get('metadata',{}).get('casmi',{})
    if casmi.get('frozen_source_sha256') == old_sha:
        casmi['frozen_source_sha256'] = sha
    patch_vt(cells,args.apply_channels in ('all','vt_only'),args.coco_extra)
    if args.apply_channels != 'none':
        contract['source'] += '\n\n' + runtime_setup(args)
    for cell in cells:
        if cell['cell_type']=='code':
            cell.update(outputs=[],execution_count=None)
    verify_cells(cells)
    helper = {}
    exec(weighted_source(args.fpnet_weight),helper)
    for n in (1,3):
        coefficients = helper['weights'](n)
        assert math.fsum(coefficients) == 1.5
        assert math.isclose(1.5*helper['combine']([4.]*(n+1),coefficients),6.,rel_tol=0,abs_tol=1e-14)
        assert math.isclose(1.5*helper['combine']([0.]*n+[1.],coefficients),args.fpnet_weight,rel_tol=0,abs_tol=1e-15)

    raw_nb = json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    if len(raw_nb)>=BUDGET:
        raise ValueError(f'Notebook is {len(raw_nb)} bytes; limit is {BUDGET-1}')
    meta.pop('id_no',None)
    meta.update(id=args.slug,title=args.slug.split('/')[-1],is_private=True)
    sources = list(meta.get('kernel_sources',[]))
    if args.apply_channels != 'none':
        sources.append(args.fpnet_kernel)
    if args.coco_extra:
        sources.append('krishnaanchal/casmi26-coco-extra-tier')
    meta['kernel_sources'] = list(dict.fromkeys(sources))
    dest.mkdir(parents=True,exist_ok=True)
    (dest/meta['code_file']).write_bytes(raw_nb)
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    return dest,len(raw_nb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=DEFAULT_BASE)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--slug',required=True)
    parser.add_argument('--fpnet-kernel')
    parser.add_argument('--fpnet-file')
    parser.add_argument('--fpnet-sha256')
    parser.add_argument('--fpnet-weight',type=float,default=.35,help='SimNP coefficient out of the baseline total 1.5')
    parser.add_argument('--apply-channels',choices=('all','vt_only','core_only','none'),default='all')
    parser.add_argument('--coco-extra',type=int,choices=(0,1),default=0)
    args=parser.parse_args()
    for slug in (args.slug,):
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_-]*',slug):
            parser.error(f'invalid Kaggle slug: {slug}')
    if args.apply_channels != 'none':
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_-]*',args.fpnet_kernel or ''):
            parser.error('--fpnet-kernel must be an owner/slug')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+\.pt',args.fpnet_file or ''):
            parser.error('--fpnet-file must be a plain .pt filename')
        if not re.fullmatch(r'[0-9a-fA-F]{64}',args.fpnet_sha256 or ''):
            parser.error('--fpnet-sha256 must contain 64 hex digits')
    if not 0<=args.fpnet_weight<=1.5:
        parser.error('--fpnet-weight must be in [0, 1.5]')
    dest,size=build(args)
    print(f'PASS | channels={args.apply_channels} | coco_extra={args.coco_extra} | bytes={size} | {dest}')


if __name__=='__main__':
    main()
