import time
from rdkit.Chem import rdMolDescriptors
LOSS_SPEC=(
 ('hexose',162.0528,'[O;R]1[C;R]([O,N,S])[C;R]([O])[C;R]([O])[C;R]([O])[C;R]1[CH2][O]'),
 ('deoxyhexose',146.0579,'[O;R]1[C;R]([O,N,S])[C;R]([O])[C;R]([O])[C;R]([O])[C;R]1[CH3]'),
 ('pentose',132.0423,'[$([O;R]1[C;R]([O,N,S])[C;R]([O])[C;R]([O])[C;R]1[CH2][O]),$([O;R]1[C;R]([O,N,S])[C;R]([O])[C;R]([O])[C;R]([O])[CH2;R]1)]'),
 ('glucuronide',176.0321,'[O;R]1[C;R]([O,N,S])[C;R]([O])[C;R]([O])[C;R]([O])[C;R]1C(=O)[O]'),
 ('sulfate',79.9568,'[#6]-O-S(=O)(=O)[O]'),
 ('phosphate',97.9769,'[#6]-O-P(=O)([O])[O]'),
 ('malonyl',86.0004,'[#6]-O-C(=O)-[CH2]-C(=O)[O]'),
 ('acetyl',42.0106,'[O,N,S]-C(=O)-[CH3]'),
 ('CO2',43.9898,'[C](=O)[O;H1,-1]'),
 ('H2O',18.0106,'[C]-[O;H1]'),
 ('NH3',17.0265,'[C]-[N;H2,H3;+0,+1]'),
 ('CH3OH',32.0262,'[#6]-[O]-[CH3]'),
)
motifs=tuple(Chem.MolFromSmarts(x[2]) for x in LOSS_SPEC)
if any(m is None for m in motifs): raise ValueError('Invalid diagnostic SMARTS')
loss_mz=np.asarray([x[1] for x in LOSS_SPEC])
loss_tol=np.maximum(.005,loss_mz*15e-6)
proton=1.0072764666
# Single-charge fragment ion options. Neutral solvents lost from the precursor
# use the protonated/deprotonated fragment convention.
carrier={'[M+Na]+':22.9892207,'[M+K]+':38.9631579,'[M+NH4]+':18.0338256,'[M+Cl]-':34.9694013}
hshifts=np.arange(-2,3)*1.007825

@lru_cache(None)
def structure(s):
    mol=Chem.MolFromSmiles(s)
    if mol is None:return np.zeros(len(motifs),dtype=bool),np.empty(0)
    flags=np.array([mol.HasSubstructMatch(m) for m in motifs])
    masses=[]
    for bond in [b for b in mol.GetBonds() if not b.IsInRing() and b.GetBondType()==Chem.BondType.SINGLE][:24]:
        fragment=Chem.FragmentOnBonds(mol,[bond.GetIdx()],addDummies=False)
        try:
            for product in Chem.GetMolFrags(fragment,asMols=True,sanitizeFrags=True):
                if Chem.GetFormalCharge(product)==0:
                    masses.append(rdMolDescriptors.CalcExactMolWt(product))
        except (ValueError,RuntimeError):
            continue
    return flags,np.unique(masses)

def prepare(frame):
    losses=np.zeros(len(motifs))
    spectra=[]
    for row in frame.itertuples(index=False):
        mz=np.asarray(row.ms2_mzs,dtype=float)
        it=np.asarray(row.ms2_normalized_intensities,dtype=float)
        ix=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(mz<float(row.precursor_mz)-.005)&(it>0)
        mz,it=mz[ix],it[ix]
        if not len(it):continue
        it=it/it.max()
        sel=it>=.02
        mz,it=mz[sel],it[sel]
        delta=float(row.precursor_mz)-mz
        for j in range(len(motifs)):
            matching=np.abs(delta-loss_mz[j])<=loss_tol[j]
            if matching.any():losses[j]=max(losses[j],float(it[matching].max()))
        order=np.argsort(-it,kind='stable')[:12]
        adduct=str(row.adduct)
        shift=carrier.get(adduct,-proton if adduct.endswith('-') else proton)
        spectra.append((mz[order],it[order],shift))
    return losses,spectra

def evidence(row,losses,spectra):
    a,b,fail=[],[],[]
    diagnostic=losses[:6]>=.10
    veto=losses[:6]>=.15
    for sm in row:
        present,mass=structure(sm)
        a.append(float(losses@present)-float(losses[:6]@(diagnostic&~present[:6])))
        fail.append(int((veto&~present[:6]).sum()))
        coverage=[]
        if len(mass):
            neutral=(mass[:,None]+hshifts).ravel()
            for mz,it,shift in spectra:
                hit=(np.abs(mz[:,None]-neutral[None,:]-shift)<=np.maximum(.005,mz*15e-6)[:,None]).any(axis=1)
                coverage.append(float(it@hit/it.sum()))
        b.append(sum(coverage)/len(coverage) if coverage else 0.)
    return a,b,fail

queries=pd.read_parquet(cache/'test.parquet',columns=['molecule_id','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities'])
prepared={str(q):prepare(g) for q,g in queries.groupby('molecule_id',sort=False)}
started=time.perf_counter()
hits={'DNL':set(),'Cleav':set(),'DNL_var':set(),'Cleav_var':set()}
for anchor in ('K0','M1'):
    orders=runs[anchor]['rankings']
    start=time.perf_counter()
    features={q:evidence(row,*prepared[q]) for q,row in orders.items()}
    elapsed=time.perf_counter()-start
    for q,(a,b,_) in features.items():
        if prepared[q][0].any():hits['DNL'].add(q)
        if any(b):hits['Cleav'].add(q)
        if max(a)>min(a):hits['DNL_var'].add(q)
        if max(b)>min(b):hits['Cleav_var'].add(q)
    for name,wa,wb,lock in [
        ('DNL_SC_light',.15,0.,False),('DNL_SC_light_KEEP1',.15,0.,True),
        ('Cleav_light',0.,.15,False),('Cleav_light_KEEP1',0.,.15,True),
        ('DNL_Cleav_combo',.15,.15,False),('DNL_Cleav_combo_KEEP1',.15,.15,True),
        ('DNL_Veto_only',0.,0.,False)]:
        rerank_start=time.perf_counter()
        result={}
        for q,row in orders.items():
            if direct.get(q,1.)>=.80:
                result[q]=row
                continue
            a,b,fail=features[q]
            if name=='DNL_Veto_only':
                if min(fail)==0 and max(fail)>0:
                    result[q]=[row[i] for i in sorted(range(len(row)),key=lambda i:(fail[i]>0,i))]
                else:result[q]=row
                continue
            prior=zscores([1/(i+1) for i in range(len(row))])
            za,zb=zscores(a),zscores(b)
            rank=sorted(range(int(lock),len(row)),key=lambda i:(-(prior[i]+wa*za[i]+wb*zb[i]),i))
            result[q]=(row[:1] if lock else [])+[row[i] for i in rank]
        runs[f'{anchor}_{name}']=dict(rankings=result,anchor=anchor,seconds=elapsed+time.perf_counter()-rerank_start,fallback_count=0)
print('M76_DNL_COVERAGE|n=150|'+'|'.join(f'{k}={len(v)}' for k,v in hits.items())+f'|total_ms_per_mol={(time.perf_counter()-started)*1000/150:.3f}',flush=True)
scorecard(truth,runs,canonical,Path('/kaggle/working'),direct)

