class Evaluation:
    def __init__(self,D,PFP):
        import pandas as pd
        self.D,self.PFP = D,PFP
        self.fold = fpnet.ModelBank([PATHS['fold0']],device='cuda:1')
        split = json.loads(Path(PATHS['holdout']).read_text())
        self.np = set(split['np_examples'])
        coco = set(split['coconut'])
        st = pd.read_parquet('work/train_structs.parquet',columns=['sid','inchikey14','key']).set_index('inchikey14')
        fs = pd.read_parquet(Path(PATHS['fold0']).with_name('split.parquet')).set_index('sid')['fold']
        keys = self.np|{k for k in coco if k in st.index and fs.get(st.loc[k,'sid'],'train') in ('np','hold')}
        frame = pd.read_parquet(PATHS['train'],columns=['inchikey14','ingest_lib','adduct','precursor_mz',
                               'ms2_mzs','ms2_normalized_intensities','collision_energy_ev','normalized_smiles'],
                               filters=[('inchikey14','in',sorted(keys)),('adduct','in',['[M+H]+','[M-H]-'])])
        queries = {}
        for r in frame.itertuples(index=False):
            key = r.inchikey14
            priority = (r.ingest_lib=='enveda-np-examples',len(r.ms2_mzs))
            if key in queries and priority<=queries[key][0]:
                continue
            prec = float(r.precursor_mz)
            if not np.isfinite(prec) or prec<=0 or len(r.ms2_mzs)<3:
                continue
            pm,pi = fpnet.prep_peaks(r.ms2_mzs,r.ms2_normalized_intensities,prec)
            if len(pm)<3:
                continue
            ce = np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [],float).reshape(-1)
            ce = ce[np.isfinite(ce)]
            item = dict(mz=pm,it=pi,prec=prec,adduct_ix=chem.adduct_index(r.adduct),
                        ce=float(ce.mean()) if len(ce) else 0.,ce_known=float(bool(len(ce))),
                        n_merged=1,mode=1. if r.adduct.endswith('+') else -1.)
            queries[key] = (priority,item,r.adduct,str(r.normalized_smiles))
        self.rows = [(key,*queries[key][1:]) for key in sorted(queries) if key in st.index]
        assert len(self.rows)==338,len(self.rows)
        assert sum(k in self.np for k,*_ in self.rows)==248
        pool = pd.read_parquet('work/pool_meta.parquet',columns=['key','src','mass'])
        self.items = [r[1] for r in self.rows]
        self.fz = np.concatenate([self.fold.logits_el(self.items[i:i+48])[0] for i in range(0,len(self.items),48)])
        self.windows = []
        for key,x,adduct,_ in self.rows:
            center = x['prec']-(1.007276 if adduct=='[M+H]+' else -1.007276)
            lo,hi = np.searchsorted(D.pmass,[center*(1-10e-6),center*(1+10e-6)])
            ids = np.arange(lo,hi)
            if key in coco:
                ids = ids[pool.src.to_numpy()[ids]>=2]
            truth = np.flatnonzero(pool.key.to_numpy()[ids]==st.loc[key,'key'])
            self.windows.append((ids,truth))
        self.best = -1

    @staticmethod
    def ensemble(fz,sz):
        scale = np.maximum(fz.std(axis=1),1e-7)/np.maximum(sz.std(axis=1),1e-7)
        return .5*fz+.5*sz*scale[:,None]

    @torch.no_grad()
    def vectors(self,model):
        model.eval()
        chunks = []
        for start in range(0,len(self.items),64):
            inp = fpnet.collate(self.items[start:start+64],'cuda')
            with torch.autocast('cuda',dtype=fpnet.autocast_dtype('cuda')):
                chunks.append(model(*inp)[0].float().cpu().numpy())
        model.train()
        return np.concatenate(chunks)

    @torch.no_grad()
    def rank(self,*vectors):
        values = []
        for i,(ids,truth) in enumerate(self.windows):
            if not len(truth):
                values.append([0]*len(vectors))
                continue
            fp = fpnet.unpack_gpu(self.PFP[torch.as_tensor(ids,device='cuda')],self.D.nbits)
            logits = torch.as_tensor(np.column_stack([v[i] for v in vectors]),device='cuda',dtype=torch.float32)
            order = torch.argsort(fp@logits,dim=0,descending=True,stable=True)[:25].cpu().numpy()
            hits = np.isin(order,truth)
            values.append(np.where(hits.any(0),hits.argmax(0)+1,0))
        return np.asarray(values)

    @staticmethod
    def metrics(ranks):
        rr = np.divide(1.,ranks,out=np.zeros_like(ranks,dtype=float),where=ranks>0)
        return rr.mean(axis=0),(ranks>0).mean(axis=0)

    def run(self,model,step,final=False):
        sim = self.vectors(model)
        ens = self.ensemble(self.fz,sim)
        polarity = np.asarray([r[2] for r in self.rows])
        variants = [self.fz,sim,ens]
        if final:
            perm = np.arange(len(sim))
            for a in ('[M+H]+','[M-H]-'):
                i = np.flatnonzero(polarity==a)
                perm[i] = np.roll(i,1)
            variants.append(sim[perm])
        ranks = self.rank(*variants)
        names = ['fold0_solo','simnp_solo','ens_fold0_simnp']+(['simnp_blind'] if final else [])
        for a in ('[M+H]+','[M-H]-','Combined'):
            ix = polarity==a if a!='Combined' else np.ones(len(ranks),bool)
            mrr, recall = self.metrics(ranks[ix])
            detail = [f'{name}={m:.6f},{r:.6f}' for name,m,r in zip(names,mrr,recall)]
            if final:
                detail.append(f'delta_spec={mrr[1]-mrr[3]:.6f}')
            emit('EVAL',f'step={step}',f'final={final}',f'cohort={a}',f'n={ix.sum()}',*detail)
        score = self.metrics(ranks)[0][1]
        if score>self.best:
            self.best = score
            final_path = RUN/'fpnet_simnp_best.pt'
            tmp = final_path.with_suffix('.tmp')
            digest = save_model(model,tmp,step)
            tmp.replace(final_path)
            emit('CHECKPOINT','best',f'step={step}',f'mrr={score:.6f}',f'sha256={digest}')
        if final:
            self.vt(step,self.fz,sim,ens)

    def vt(self,step,*vectors):
        from threadpoolctl import threadpool_limits
        from rdkit import RDLogger
        RDLogger.DisableLog('rdApp.*')
        d = next(p.parent for p in ROOT.rglob('vt_mass.npy') if 'casmi26-vt0' in p.parts)
        vm,off,data = [np.load(d/f'vt_{k}.npy',mmap_mode='r') for k in ('mass','off','smiles')]
        prior = np.load(next(ROOT.rglob('vt_lp_e1.npy')),mmap_mode='r')
        bits = np.load('work/fp_bits.npy')
        results = {}
        with threadpool_limits(limits=1,user_api='blas'):
            for i,(key,x,a,s) in enumerate(self.rows):
                if key not in self.np:
                    continue
                truth = chem.raw_fingerprint(s)
                tk = chem.score_key(s)
                if truth is None or not tk:
                    continue
                m = x['prec']-(1.007276 if a=='[M+H]+' else -1.007276)
                lo,hi = np.searchsorted(vm,[m*(1-5e-6),m*(1+5e-6)])
                lp = np.asarray(prior[lo:hi],np.float64)
                lp[~np.isfinite(lp)] = 0.
                cand,ps,seen = [],[],{tk}
                for j in np.argsort(-lp,kind='stable')[:48]:
                    ix = lo+j
                    sm = bytes(data[int(off[ix]):int(off[ix+1])]).decode('ascii')
                    sk = chem.score_key(sm)
                    if not sk or sk in seen:
                        continue
                    fp = chem.raw_fingerprint(sm)
                    if fp is not None:
                        cand.append(fp[bits])
                        ps.append(lp[j])
                        seen.add(sk)
                if len(cand)<14:
                    continue
                fp = np.asarray(cand,np.float32)
                scores = fp@vectors[0][i]
                shortlist = np.argsort(-((scores-scores.mean())/max(scores.std(),1e-8)+.25*np.asarray(ps)),kind='stable')[:14]
                fp = np.vstack((truth[bits],fp[shortlist]))
                v = [int(np.flatnonzero(np.argsort(-(fp@z[i]),kind='stable')==0)[0])+1 for z in vectors]
                results.setdefault(a,[]).append(v)
        for a in ('[M+H]+','[M-H]-','Combined'):
            rows = sum(results.values(),[]) if a=='Combined' else results.get(a,[])
            mrr = self.metrics(np.asarray(rows))[0] if rows else [np.nan]*3
            emit('VT15',f'step={step}',f'cohort={a}',f'n={len(rows)}','truth_inserted=True',
                 *(f'{n}={m:.6f}' for n,m in zip(('fold0_solo','simnp_solo','ens_fold0_simnp'),mrr)))
