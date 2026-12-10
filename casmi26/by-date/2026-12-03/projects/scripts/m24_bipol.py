class Bipolar(Simulated):
    def __init__(self,D):
        super().__init__(D)
        dst=next(p.parent for p in ROOT.rglob('sim_neg_src_idx.npy') if 'casmi26-sim-coconut-neg-corpus' in p.parts)
        manifest=json.loads((dst/'manifest.json').read_text())
        assert manifest['adduct']=='[M-H]-' and manifest['src_idx_unique']
        assert manifest['train_overlap']==manifest['val_overlap']==0
        assert manifest['fiora_sha256']=='f055f4876db8b595196a60b0608a4d0829c09249b360003e034200b53dd91ad8'
        self.neg_src,self.neg_ce,self.neg_mz,self.neg_it,self.neg_n = [
            np.load(dst/f'sim_neg_{f}.npy',mmap_mode='r') for f in ('src_idx','ce','mz','it','npeaks')]
        n=len(self.neg_src)
        assert n==manifest['n_total'] and len(np.unique(self.neg_src))==n
        assert np.all((self.neg_src>=0)&(self.neg_src<len(self.mass)))
        assert self.neg_mz.shape==self.neg_it.shape==(n,64)
        assert self.neg_ce.shape==self.neg_n.shape==(n,) and np.isfinite(self.neg_ce).all()
        assert np.all((self.neg_n>0)&(self.neg_n<=64))
        self.neg_adduct = chem.adduct_index('[M-H]-')
        emit('NEG_CORPUS',f'n={n}','index_unique=True','val_overlap=0')

    def negative_item(self,j):
        i=self.neg_src[j]
        prec=self.mass[i]-1.007276
        n=self.neg_n[j]
        mz,it=fpnet.prep_peaks(self.neg_mz[j,:n].astype(np.float32),self.neg_it[j,:n].astype(np.float32),prec)
        return dict(mz=mz,it=it,prec=prec,adduct_ix=self.neg_adduct,ce=float(self.neg_ce[j]),
                    ce_known=1.,n_merged=1,mode=-1.)


def bipolar_worker(wid,q,mixed):
    torch.set_num_threads(1)
    D,S=G['D'],G['SIM']
    D.rng=np.random.default_rng(args.seed*1000+wid+1)
    n_pos=round(args.bs*.18) if mixed else 0
    n_neg=round(args.bs*.12) if mixed else 0
    while True:
        ids=D.sample_ids(args.bs-n_pos-n_neg)
        items=[D.item(int(i),args.merge_p,True) for i in ids]
        pos=D.sid2pid[D.sid[ids]]
        neg=D.negatives(pos)
        if mixed:
            pos_sim=D.rng.choice(len(S.mass),n_pos,replace=False)
            ng=D.rng.choice(len(S.neg_src),n_neg,replace=False)
            items.extend(S.item(i) for i in pos_sim)
            items.extend(S.negative_item(j) for j in ng)
            sim_ids=np.r_[pos_sim,S.neg_src[ng]]
            pos=np.r_[pos,len(D.pmass)+sim_ids]
            neg=np.concatenate([neg,S.negatives(D,sim_ids)])
        q.put((tuple(t.numpy() for t in fpnet.collate(items,'cpu')),pos,neg))


def pin_eval(filename,folder,sha):
    f=next(p for p in ROOT.rglob(filename) if folder in p.parts)
    with f.open('rb') as h:
        assert __import__('hashlib').file_digest(h,'sha256').hexdigest()==sha
    return str(f)


def save_v2(model,label,step,score=None):
    out=RUN/f'fpnet_simnp_v2_{label}.pt'
    tmp=out.with_suffix('.tmp')
    digest=save_model(model,tmp,step)
    torch.load(tmp,map_location='meta',weights_only=True)
    tmp.replace(out)
    emit('CHECKPOINT',label,f'step={step}',f'sha256={digest}',*([f'mrr={score:.6f}'] if score is not None else []))


class BipolarEvaluation(Evaluation):
    def __init__(self,D,PFP):
        super().__init__(D,PFP)
        s1=pin_eval('fpnet_simnp_final.pt','casmi-fpnet-simnp-holdout','1bac617ef8498f5879be8289bccd4ccaa15b7b435dc3974136f93ad76431b0ee')
        s2=pin_eval('fpnet_simnp_s2_best.pt','casmi-fpnet-simnp-s2','26697878391a50690446c84f9f1ec41dad80b8be12502a593c26faed2791ac46')
        self.refs=[]
        for p in (s1,s2):
            bank=fpnet.ModelBank([p],device='cuda:1')
            self.refs.append(np.concatenate([bank.logits_el(self.items[i:i+48])[0] for i in range(0,len(self.items),48)]))
            del bank

    def run(self,model,step,final=False):
        z=self.vectors(model)
        s1,s2=self.refs
        names=['fold0','s1','s2_best','v2_solo','ens_s1_s2','ens_3way_simnp']
        vectors=[self.fz,s1,s2,z,.5*(s1+s2),(s1+s2+z)/3.]
        p=np.asarray([r[2] for r in self.rows])
        if final:
            self.vt_names=tuple(names)
            ix=np.arange(len(z))
            for a in ('[M+H]+','[M-H]-'):
                g=np.flatnonzero(p==a)
                ix[g]=np.roll(g,1)
            vectors.append(z[ix])
            names.append('v2_blind')
        ranks=self.rank(*vectors)
        for a in ('[M+H]+','[M-H]-','Combined'):
            ix=p==a if a!='Combined' else np.ones(len(p),bool)
            m,rec=self.metrics(ranks[ix])
            parts=[f'{k}={v:.6f},{r:.6f}' for k,v,r in zip(names,m,rec)]
            if final:
                parts.append(f'delta_spec={m[3]-m[-1]:.6f}')
            emit('EVAL',f'step={step}',f'cohort={a}',f'n={ix.sum()}',*parts)
        mrr=self.metrics(ranks)[0][3]
        if mrr>self.best:
            self.best=mrr
            save_v2(model,'best',step,mrr)
        if final:
            self.vt(step,*vectors[:-1])
