"""Replay the exact final pipeline against an explicit external query directory.

All adaptations affect input routing and source hashes. Candidate ranking remains
as archived. A receipt records each source before and after transformation.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path


def adapt_frozen(encoded, competition):
    notebook=json.loads(base64.b64decode(encoded))
    changes=[]
    for index in (26,28):
        cell=notebook['cells'][index]
        source=''.join(cell['source'])
        before=source
        if index==26:
            old="COMP = os.path.dirname(find('test.parquet'))"
            new=f"COMP = {str(competition)!r}"
        else:
            old="assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
            new=f"assert comp == {str(competition.resolve())!r}"
        if source.count(old)!=1:
            raise ValueError(f'Frozen routing anchor changed in cell {index}')
        source=source.replace(old,new)
        cell['source']=source
        changes.append(dict(cell=index,before=hashlib.sha256(before.encode()).hexdigest(),
                            after=hashlib.sha256(source.encode()).hexdigest()))
    raw=json.dumps(notebook).encode()
    return base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest(),changes


def adapt_outer(index,source,competition):
    replacements={
        15:('test = pd.read_parquet(files[0])',f'test = pd.read_parquet({str(competition / "test.parquet")!r})'),
        16:('te = pd.read_parquet(test_paths[0])',f'te = pd.read_parquet({str(competition / "test.parquet")!r})'),
        20:('pd.read_parquet(locate("test.parquet"),',f'pd.read_parquet({str(competition / "test.parquet")!r},'),
        21:('                if given is not None:',
            f'                if given is None and name == "test.parquet":\n                    given = {str(competition / "test.parquet")!r}\n                if given is not None:')}
    if index in replacements:
        old,new=replacements[index]
        if source.count(old)!=1:
            raise ValueError(f'Outer routing anchor changed in cell {index}')
        return source.replace(old,new)
    return source


def run(notebook_path, competition, output):
    competition=competition.resolve();output=output.resolve()
    for filename in ['train.parquet','test.parquet','sample_submission.csv']:
        if not (competition/filename).is_file():
            raise ValueError(f'Missing replay input {filename}')
    if (output/'submission.csv').exists() or (output/'work/spec_meta.parquet').exists():
        raise ValueError('Replay requires a fresh output directory')
    output.mkdir(parents=True,exist_ok=True)
    os.chdir(output)
    notebook=json.loads(notebook_path.read_text())
    scope={'__name__':'__main__'}
    changes=[]
    for index,cell in enumerate(notebook['cells']):
        source=adapt_outer(index,''.join(cell['source']),competition)
        if index==2:
            anchor="_ids = pd.read_parquet(COMP / 'test.parquet'"
            if source.count(anchor)!=1:
                raise ValueError('Outer input routing anchor changed')
            source=source.replace(anchor,f"COMP = Path({str(competition)!r})\n"+anchor)
            source=source.replace("ROOT = Path('/kaggle/working');",f"ROOT = Path({str(output)!r});")
        # Figure-only cells are skipped in this replay. All prediction cells run.
        if index in (0,3,4,17):
            continue
        print('E006 OUTER CELL',index,'START',flush=True)
        exec(compile(source,f'e006_outer_{index}','exec'),scope)
        if index==5:
            encoded,sha,changes=adapt_frozen(scope['FROZEN_B64'],competition)
            scope['FROZEN_B64']=encoded
            scope['FROZEN_SHA256']=sha
            scope['SHOW']=False
        print('E006 OUTER CELL',index,'DONE',flush=True)
    from capture import capture
    receipt=capture(output/'submission.csv',scope['SAMPLE_IDS'],output/'e006_capture')
    receipt.update(source_version=373056331,adaptations=changes,
                   final_writer_executed=True,training_exclusions_verified=False,
                   reference_exclusions_verified=False)
    temporary=output/'e006_replay_receipt.json.tmp'
    temporary.write_text(json.dumps(receipt,indent=2))
    temporary.replace(output/'e006_replay_receipt.json')
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--notebook',type=Path,required=True)
    p.add_argument('--competition',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(run(args.notebook.resolve(),args.competition,args.output),indent=2))
