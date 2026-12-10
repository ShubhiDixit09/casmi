from pathlib import Path
import json,sys,subprocess,time
import numpy as np
import pandas as pd

start=time.monotonic()
root=Path('/kaggle/input')
def one(name,slug):
    files=[p for p in root.rglob(name) if slug in p.parts]
    if len(files)!=1: raise ValueError(f'{slug}/{name}: {files}')
    return files[0]
wheel=one('rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl','rdkit-2026-3-3-wheel')
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True,stdout=subprocess.DEVNULL)
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from functools import lru_cache
if rdBase.rdkitVersion!='2026.03.3': raise RuntimeError(rdBase.rdkitVersion)
RDLogger.DisableLog('rdApp.*')

comp='enveda-CASMI26-molecule-id-mass-spectra'.lower()
tests=[p for p in root.rglob('test.parquet') if comp in str(p).lower()]
if len(tests)!=1: raise ValueError(tests)
test_path=tests[0]
cols=['adduct','precursor_mz','instrument_type']
def annotate(frame):
    mz=frame.precursor_mz.to_numpy(dtype=float)
    ad=frame.adduct.to_numpy()
    s=frame.instrument_type.fillna('').str.lower().str.replace(r'[^a-z0-9]','',regex=True)
    frame=frame.assign(engine_nm=engine_mass(mz,ad),pubchem_nm=pubchem_mass(mz,ad))
    return frame.assign(inst=np.select([s.str.contains('timstof'),s.str.contains('qtof|quadrupoletimeofflight'),s.str.contains('orbitrap|qexactive|exploris|fusion')],['timsTOF','QTOF','Orbitrap'],default='Other'))
test=annotate(pd.read_parquet(test_path,columns=['molecule_id']+cols))
if test.molecule_id.nunique()!=400: raise ValueError('Expected 400 preview molecules')
def spreads(frame,column,channel,inst):
    g=frame.groupby('molecule_id')[column].agg(['count','min','max','median'])
    multi=g['count'].ge(2)
    span=g['max']-g['min']
    ppm=1e6*span/g['median']
    exact2=g['count'].eq(2)
    unmap=frame.loc[frame[column].isna(),'molecule_id'].nunique()
    print(f'TEST400_SPREAD|channel={channel}|inst={inst}|n={len(g)}|spectra={len(frame)}|multi={multi.sum()}|gt10ppm={(multi&(ppm>10)).sum()}|gt20ppm={(multi&(ppm>20)).sum()}|gt35ppm={(multi&(ppm>35)).sum()}|gt05Da={(multi&(span>.5)).sum()}|exact2_gt10ppm={(exact2&(ppm>10)).sum()}|exact2_gt20ppm={(exact2&(ppm>20)).sum()}|exact2_gt35ppm={(exact2&(ppm>35)).sum()}|exact2_gt05Da={(exact2&(span>.5)).sum()}|unmapped_molecules={unmap}|unmapped_spectra={frame[column].isna().sum()}',flush=True)
for ch in ('engine','pubchem'):
    spreads(test,ch+'_nm',ch,'ALL')
    for inst in ('timsTOF','QTOF','Orbitrap','Other'):
        spreads(test.loc[test.inst.eq(inst)],ch+'_nm',ch,inst)
probe=['[M+Na]+','[M+NH4]+','[M+FA-H]-','[M+CH2O2-H]-','[M+HCOO]-']
for a in probe:
    ad=np.array([a])
    print(f'TEST_ADDUCT|adduct={a}|molecules={test.loc[test.adduct.eq(a),"molecule_id"].nunique()}|spectra={test.adduct.eq(a).sum()}|engine_offset={500-engine_mass(np.array([500.]),ad)[0]:.9f}|pubchem_offset={500-pubchem_mass(np.array([500.]),ad)[0]:.9f}',flush=True)
print('TEST_UNMAPPED|'+json.dumps(test.loc[test.engine_nm.isna()|test.pubchem_nm.isna(),'adduct'].value_counts(dropna=False).to_dict()),flush=True)

panel=one('panel.parquet','casmi26-natural-product-panel-benchmark')
npkeys=set(pd.read_parquet(panel,columns=['molecule']).molecule.dropna().astype(str))
train=annotate(pd.read_parquet(test_path.with_name('train.parquet'),columns=cols+['inchikey14','ingest_lib','normalized_smiles']).rename(columns={'normalized_smiles':'smiles'}))
train=train.loc[train.inchikey14.notna()&train.smiles.notna()]
np_rows=train.loc[train.ingest_lib.eq('enveda-np-examples')&train.inchikey14.astype(str).isin(npkeys)]
@lru_cache(None)
def mass(s):
    m=Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcExactMolWt(m) if m is not None else np.nan
def drift(rows,tag,label,expected):
    rows=rows.copy()
    rows['truth_mass']=rows.smiles.map(mass)
    for ch in ('engine','pubchem'):
        ppm=1e6*(rows[ch+'_nm']/rows.truth_mass-1)
        grouped=ppm.groupby(rows.inchikey14)
        median=grouped.median().dropna().abs()
        best=ppm.abs().groupby(rows.inchikey14).min().reindex(median.index)
        finite=ppm.notna()
        print(f'{tag}|cohort={label}|channel={ch}|n={len(median)}|expected={expected}|spectra={finite.sum()}|spec_gt10ppm={(ppm.abs()>10).sum()}|spec_gt20ppm={(ppm.abs()>20).sum()}|spec_gt35ppm={(ppm.abs()>35).sum()}|median_gt10ppm={(median>10).sum()}|median_gt15ppm={(median>15).sum()}|median_gt20ppm={(median>20).sum()}|median_gt30ppm={(median>30).sum()}|has_clean_spec_lt10ppm_when_median_fails={((median>10)&(best<10)).sum()}|recoverable_at_35ppm={((median>10)&(median<=35)).sum()}',flush=True)
print(f'NP_PANEL_JOIN|benchmark={len(npkeys)}|matched={np_rows.inchikey14.nunique()}|instruments={np_rows.inst.value_counts().to_dict()}',flush=True)
drift(np_rows,'NP250_DRIFT','benchmark_all_spectra',250)
rng=np.random.default_rng(101)
for inst in ('QTOF','timsTOF'):
    eligible=train.loc[train.inst.eq(inst)]
    # Stratify deterministically across precursor-m/z quantiles, grouping by molecule.
    centers=eligible.groupby('inchikey14').precursor_mz.median().dropna().sort_values(kind='stable')
    if len(centers)<1000: raise ValueError(f'{inst}: {len(centers)} eligible molecules')
    keys=[centers.index[rng.integers(a,b)] for a,b in zip(np.linspace(0,len(centers),1001,dtype=int)[:-1],np.linspace(0,len(centers),1001,dtype=int)[1:])]
    drift(eligible.loc[eligible.inchikey14.isin(keys)],'TRAIN_INST_DRIFT',inst,1000)
print(f'DRIFT_DONE|secs={time.monotonic()-start:.2f}',flush=True)
