from rdkit import DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
evicted = [f'm76_{i:03}' for i in (7,9,10,11,12,14,19,23,24,27)]
absent = [f'm76_{i:03}' for i in (1,35,47,53,59,60,67,78,89,106)]
def read(path):
    return json.loads((cache/path).read_text())
def ranks(path):
    return pd.read_csv(cache/path, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.str.split(';').to_dict()
original = pd.read_parquet(cache/'ground_truth.parquet').set_index('query_id').true_smiles.to_dict()
truth = {q:canonical(original[q]) for q in evicted+absent}
direct = read('direct_lib_sim.json')
prefix = 'pre_vt_state/'
eng = read(prefix+'eng_lists.json')
pc = read(prefix+'pc_lists.json')
overlay = read(prefix+'rank2_overlay.json')
print('EVICTION_OVERLAY|'+json.dumps(overlay),flush=True)
stages = {name:ranks(prefix+file) for name,file in [
    ('e004','submission_e004_control.csv'), ('e006','submission_e006_control.csv'),
    ('frozen_final','submission_baseline0465.csv'), ('before_mass_lead','submission_before_mass_lead.csv'),
    ('before_dualsync','submission_pre_dualsync.csv'), ('before_extlib','submission_pre_apex_extlib.csv'),
    ('before_p5tail','submission_pre_p5tail.csv'), ('before_fr325','submission_pre_fr325.csv'),
    ('before_aprior','submission_pre_aprior.csv'), ('before_npx','submission_pre_npx.csv'),
    ('before_e180x','submission_pre_e180x.csv'), ('pre_vt','submission.csv')] if (cache/prefix/file).is_file()}
stages.update({name:ranks(name+'_submission.csv') for name in ('k0','k2','m1')})
def where(q,row):
    return next((i for i,s in enumerate(row[:25],1) if s and canonical(s)==truth[q]),None)
def tan(q,s):
    a,b=Chem.MolFromSmiles(original[q]),Chem.MolFromSmiles(s)
    return round(DataStructs.TanimotoSimilarity(gen.GetFingerprint(a),gen.GetFingerprint(b)),4) if a and b else None
for q in evicted:
    tops={name:stages[name][q][0] for name in ('k0','k2','m1')}
    d=dict(q=q,truth=truth[q],direct=direct.get(q),engine2=canonical(eng[q]['smiles'][0]),
           top={name:canonical(s) for name,s in tops.items()},
           tan={name:tan(q,tops[name]) for name in ('k0','m1')},
           ranks={name:where(q,rows.get(q,[])) for name,rows in stages.items()})
    print('EVICTION_ROW|'+json.dumps(d,separators=(',',':')),flush=True)

def one(name,slug):
    files=[p for p in Path(root).rglob(name) if slug in p.parts]
    if len(files)!=1:
        raise ValueError(f'Expected one {slug}/{name}: {files}')
    return files[0]
pfile=one('pool_meta.parquet','casmi26-v2-pool')
pool=pd.read_parquet(pfile,columns=['key','mass','smiles'])
structs=pd.read_parquet(pfile.with_name('train_structs.parquet'),columns=['inchikey14','key'])
obs=pd.read_parquet(cache/'test.parquet',columns=['molecule_id','adduct','precursor_mz'])
mass_h=1.007276466812
offset={'[M+H]+':mass_h,'[M-H]-':-mass_h,'[M+Na]+':22.989220702}
isotope=1.003354835
summary=dict(in_pool=0,at_35ppm_or_0012Da=0,by_adduct_clean=0,by_isotope_offset=0,truly_absent=0)
for q in absent:
    mol=Chem.MolFromSmiles(original[q])
    raw=Chem.MolToInchiKey(mol)[:14]
    mass=rdMolDescriptors.CalcExactMolWt(mol)
    keys={truth[q],raw}|set(structs.loc[structs.inchikey14.isin([raw,truth[q]]),'key'])
    # Scan the entire main pool for known keys. Within a 2.2-Da band, additionally
    # canonicalize exact-formula candidates to recover alternate tautomer keys.
    nearby=pool.loc[pool.mass.between(mass-2.2,mass+2.2)]
    form=rdMolDescriptors.CalcMolFormula(mol)
    def match(s):
        m=Chem.MolFromSmiles(s)
        return m is not None and rdMolDescriptors.CalcMolFormula(m)==form and canonical(s)==truth[q]
    keyed=pool.loc[pool.key.isin(keys) & pool.mass.between(mass-2.2,mass+2.2)]
    scanned=nearby.loc[nearby.smiles.map(match)]
    masses=np.unique(pd.concat([keyed.mass,scanned.mass]).dropna().to_numpy())
    members=bool(len(masses))
    spec=[]
    wide=exact=shift=False
    for row in obs.loc[obs.molecule_id.astype(str).eq(q)].itertuples(index=False):
        neutral=float(row.precursor_mz-offset[row.adduct]) if row.adduct in offset else None
        gap=np.abs(masses-neutral) if members and neutral is not None else np.array([])
        s10=bool(len(gap) and (gap<=masses*1e-5).any())
        s35=bool(len(gap) and (gap<=np.maximum(masses*35e-6,.012)).any())
        shifted=bool(len(gap) and any((abs(masses-neutral+i*isotope)<=np.maximum(masses*35e-6,.012)).any() for i in (-2,-1,1,2)))
        spec.append([row.adduct,float(row.precursor_mz),neutral,round((neutral/mass-1)*1e6,2) if neutral is not None else None,s10,s35,shifted])
        exact|=s10
        wide|=s35
        shift|=shifted
    clean=exact and not all(s[4] for s in spec)
    shift_only=shift and not wide
    pc_candidates=(pc.get(q) or {}).get('pc',[])
    print('QTOF_ROW|'+json.dumps(dict(q=q,pool=members,masses=masses.tolist(),at10=exact,wide=wide,
          best_adduct_only=clean,isotope_only=shift_only,saved_pubchem_hit=any(canonical(s)==truth[q] for s in pc_candidates),
          spectra=spec),separators=(',',':')),flush=True)
    for k,v in zip(summary,(members,wide,clean,shift_only,not members)):
        summary[k]+=v
print('QTOF_RECOVERABLE|total=10'+''.join(f'|{k}={v}' for k,v in summary.items())+'|scope=mounted_main_pool',flush=True)
