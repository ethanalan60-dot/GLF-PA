from study import *
from collections import Counter,defaultdict
from scipy.stats import rankdata
# Weighted ridge is solved explicitly in seven dimensions.
from math import ceil,floor
NAMES=['entropy_mean','entropy_p90','disagreement_mean','disagreement_p90','bg_affinity','fg_opposition','foreground_fraction']
ARMS=['uniform_random','entropy_diverse','gl_disagreement_diverse','risk_diverse','risk_no_prototype','risk_no_diversity']
def unit(z):
    norm=np.linalg.norm(z,axis=-1,keepdims=True)
    return z/np.maximum(norm,1e-12)
def folds(sp,ids):
    info=data();groups=defaultdict(list)
    mult=len({info[i]['plot_id'] for i in ids})>=2
    for i in ids:
        r=info[i];g=r['plot_id'] if mult else (r['plot_id'],r['y0']//8192,r['x0']//8192)
        groups[str(g)].append(i)
    def gap(i,j):
        a,b=info[i],info[j]
        if a['orthomosaic_id']!=b['orthomosaic_id']:return np.inf
        return np.hypot(max(b['x0']-a['x0']-a['width'],a['x0']-b['x0']-b['width'],0),
                        max(b['y0']-a['y0']-a['height'],a['y0']-b['y0']-b['height'],0))
    def overlap(i,j):
        a,b=info[i],info[j]
        return a['orthomosaic_id']==b['orthomosaic_id'] and abs(a['x0']-b['x0'])<a['width'] and abs(a['y0']-b['y0'])<a['height']
    flags={i:(bm(info[i]['audit_mask_path'])[bm(info[i]['valid_mask'])]) for i in ids}
    for nf in range(min(4,len(groups)),1,-1):
        bins=[[] for _ in range(nf)]
        for g in sorted(groups,key=lambda s:(-len(groups[s]),subseed('oof_group',BASE['seeds']['split'],sp,s))):
            bins[min(range(nf),key=lambda j:len(bins[j]))].extend(groups[g])
        fs=[]
        for j,held in enumerate(bins):
            for buf in (1024,512,0):
                train=[i for i in ids if i not in held and all(not overlap(i,h) and gap(i,h)>=buf for h in held)]
                if train and any(flags[i].any() for i in train) and any((~flags[i]).any() for i in train):
                    fs.append(dict(fold=j,train=train,held=held,buffer_px=buf,excluded=[i for i in ids if i not in train+held],
                                   groups={g:xs for g,xs in groups.items() if set(xs)&set(held)},unit='plot' if mult else '8192px block'));break
        if len(fs)==nf:return fs
    return []
def grid(i):
    b=loadfeat(i)
    return unit(b['features'][0].float().numpy())
def proto(ids):
    fg=[];bg=[]
    for i in ids:
        r=data()[i];v=bm(r['valid_mask']);a=bm(r['audit_mask_path']);z=grid(i)
        for acc,w in [(fg,a&v),(bg,~a&v)]:
            weight=cv2.resize(w.astype('float32'),(37,37),interpolation=cv2.INTER_AREA).ravel()
            if weight.sum()>0:acc.append(unit(weight@z/weight.sum()))
    require(fg and bg,'prototype classes absent')
    return np.stack([unit(np.mean(fg,axis=0)),unit(np.mean(bg,axis=0))])
def make_features(i,pp,prototypes,truth=None):
    r=data()[i];v=bm(r['valid_mask']);a,b,p=pp;teacher=clean(p,v);z=grid(i)
    qgrid=1/(1+np.exp(-((z@prototypes[0]-z@prototypes[1])/.1)))
    q=cv2.resize(qgrid.reshape(37,37),(v.shape[1],v.shape[0]),interpolation=cv2.INTER_LINEAR)
    safe=np.clip(p.astype('float64'),1e-10,1-1e-10)
    ent=-(safe*np.log2(safe)+(1-safe)*np.log2(1-safe));dis=np.abs(a-b)
    result=[];weights=[]
    for y in range(0,v.shape[0],256):
        for x in range(0,v.shape[1],256):
            sl=np.s_[y:y+256,x:x+256];vv=v[sl];n=int(vv.sum())
            if n/(256*256)<.95:continue
            m=teacher[sl];fg=vv&m;bg=vv&~m;ee=ent[sl][vv];dd=dis[sl][vv];qq=q[sl]
            row=dict(species=r['species'],image_id=i,ROI_id=sig(['original_K16_core',i,x,y,256]),x=x,y=y,valid_pixels=n,
                 **dict(zip(NAMES,[float(ee.mean()),float(np.quantile(ee,.9)),float(dd.mean()),float(np.quantile(dd,.9)),
                  float(qq[bg].mean()) if bg.any() else 0.,float((1-qq[fg]).mean()) if fg.any() else 0.,float(fg.sum()/n)])))
            if truth is not None:
                row.update(fn_rate=float((bg&truth[sl]).sum()/n),fp_rate=float((fg&~truth[sl]).sum()/n))
            plane=np.zeros(v.shape,np.float32);plane[sl]=vv
            weights.append(cv2.resize(plane,(37,37),interpolation=cv2.INTER_AREA).ravel())
            result.append(row)
    vectors=unit(np.asarray(weights)@z).astype('float32') if weights else np.empty((0,1024),np.float32)
    return result,vectors
def ridge(rows0,names):
    freq=Counter(r['image_id'] for r in rows0);w=np.array([len(rows0)/(len(freq)*freq[r['image_id']]) for r in rows0])
    X=np.array([[r[k] for k in names] for r in rows0]);mu=np.average(X,axis=0,weights=w)
    sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=w));sd[sd==0]=1
    z=(X-mu)/sd;fits=[]
    for tgt in ('fn_rate','fp_rate'):
        y=np.array([r[tgt] for r in rows0]);ym=np.average(y,weights=w);zm=np.average(z,axis=0,weights=w);zc=z-zm
        coef=np.linalg.solve(zc.T@(w[:,None]*zc)+np.eye(z.shape[1]),zc.T@(w*(y-ym)))
        intercept=float(ym-zm@coef)
        fits.append(dict(coef=coef.tolist(),intercept=intercept,weighted_fit_rmse=float(np.sqrt(np.average((z@coef+intercept-y)**2,weights=w)))))
    return dict(columns=names,mean=mu.tolist(),scale=sd.tolist(),fits=fits,rows=len(w),images=len(freq),weight_mean=float(w.mean()))
def score_model(rows0,model):
    x=np.array([[r[k] for k in model['columns']] for r in rows0])
    z=(x-np.array(model['mean']))/np.array(model['scale'])
    c=x[:,model['columns'].index('foreground_fraction')]
    aa=[z@np.array(f['coef'])+f['intercept'] for f in model['fits']]
    fn=np.clip(aa[0],0,1-c);fp=np.clip(aa[1],0,c)
    require(np.all(fn+fp<=1+1e-12) and np.all(fp[c==0]==0) and np.all(fn[c==1]==0),'physical risk constraints')
    return fn,fp
def ranking(a):
    x=rankdata(a,method='average');return (x-x.min())/(x.max()-x.min()) if x.max()>x.min() else np.full(len(x),.5)
def queues(sp,items,emb,learned):
    seed=BASE['seeds']['acquisition'];n=len(items);bmax=ceil(.2*n);emax=bmax//5
    ids=[r['ROI_id'] for r in items];strata=np.array([r['foreground_fraction']>=.01 for r in items],int)
    groups=[sorted(np.where(strata==g)[0],key=lambda j:subseed('exploration',seed,sp,ids[j])) for g in (0,1)]
    masses=np.array([len(g)*emax/n for g in groups]);quota=np.floor(masses).astype(int)
    for j in sorted((0,1),key=lambda j:(-(masses[j]-quota[j]),j))[:emax-sum(quota)]:quota[j]+=1
    # Interleave exact largest-remainder quotas by cumulative proportional deficit.
    used=[0,0];shared=[]
    for j in range(emax):
        g=max((h for h in (0,1) if used[h]<quota[h]),key=lambda h:((j+1)*quota[h]/emax-used[h],-h))
        shared.append(groups[g][used[g]]);used[g]+=1
    ties=np.array([subseed('break_tie',seed,sp,i) for i in ids],dtype='uint64')
    random_order=sorted(set(range(n))-set(shared),key=lambda j:subseed('random_exploit',seed,sp,ids[j]))
    out=[];explore=[dict(species=sp,slot=(j+1)*5,ROI_id=ids[k],stratum=int(strata[k]),quota_near_bg=int(quota[0]),quota_fg=int(quota[1])) for j,k in enumerate(shared)]
    scores={'uniform_random':np.zeros(n),'entropy_diverse':[r['entropy_mean'] for r in items],
            'gl_disagreement_diverse':[r['disagreement_mean'] for r in items]}
    if learned:
        scores.update(risk_diverse=[r['risk_pixels'] for r in items],risk_no_diversity=[r['risk_pixels'] for r in items],
                      risk_no_prototype=[r['no_proto_pixels'] for r in items])
    for arm,raw in scores.items():
        rank=ranking(raw);usable=np.ones(n,bool);usable[shared]=False;distance=np.ones(n);index=0
        for step in range(1,bmax+1):
            if step%5==0:j=shared[step//5-1]
            elif arm=='uniform_random':j=random_order[index];index+=1
            else:
                acq=rank if step==1 or arm=='risk_no_diversity' else .8*rank+.2*distance
                best=np.where(usable & (acq==acq[usable].max()))[0];j=best[np.argmin(ties[best])]
            usable[j]=False;distance=np.minimum(distance,np.clip((1-emb@emb[j])/2,0,1))
            r=items[j];out.append(dict(species=sp,arm=arm,slot=step,exploration=step%5==0,ROI_id=ids[j],image_id=r['image_id'],x=r['x'],y=r['y'],
                        valid_pixels=r['valid_pixels'],rank=float(rank[j]),base_score=float(raw[j]),at05=step<=ceil(.05*n),at10=step<=ceil(.1*n),at20=True))
    return out,explore
def run_risk(phase):
    init_gpu();scope=PILOT if phase=='pilot' else list(read(SPLIT));universe=WORK/'results/e3'/phase/'candidates/candidates.parquet'
    indexed={r['ROI_id']:r for r in pq.read_table(universe).to_pylist()}
    out=WORK/'results/e3'/phase/'freeze';all_oof=[];all_scores=[];all_queues=[];all_shared=[];fold_records=[];models={};files=[]
    for sp in scope:
        part=read(SPLIT)[sp]['16'];sup=part['support'];fs=folds(sp,sup);oo=[];full=proto(sup);spdir=out/'models'/sp
        for f in fs:
            k,rec=fit_head(sp,f['train'],f['held'],'soft',consumer='e3-oof',phase=phase)
            pt=proto(f['train'])
            for i,pp in predict_head(rec['head'],f['held']):
                truth=bm(data()[i]['audit_mask_path'])
                rows0,_=make_features(i,pp,pt,truth)
                for r in rows0:r.update(fold=f['fold'],training_sha256=sig(f['train']),fold_teacher=k)
                oo.extend(rows0)
            for role in ('train','held','excluded'):
                for i in f[role]:
                    fold_records.append(dict(species=sp,fold=f['fold'],role=role,image_id=i,buffer_px=f['buffer_px'],unit=f['unit'],training_sha256=sig(f['train']),run_id=k))
        if fs:require({r['image_id'] for r in oo}==set(sup),'OOF coverage')
        all_oof.extend(oo);model=ridge(oo,NAMES) if oo else None
        nop=ridge(oo,[k for k in NAMES if k not in ('bg_affinity','fg_opposition')]) if oo else None
        sc=[];vec=[]
        for i in part['train']:
            rs,vs=make_features(i,probs(i),full)
            for r in rs:
                u=indexed[r['ROI_id']]
                require(u['image_id']==i and u['teacher_foreground_fraction']==r['foreground_fraction'] and u['valid_pixels']==r['valid_pixels'],'universe mismatch')
            sc.extend(rs);vec.append(vs)
        em=np.concatenate(vec)
        if model:
            fn,fp=score_model(sc,model);an,ap=score_model(sc,nop)
            for j,r in enumerate(sc):
                n=r['valid_pixels'];r.update(pred_fn=float(fn[j]),pred_fp=float(fp[j]),fn_pixels=float(fn[j]*n),fp_pixels=float(fp[j]*n),
                    risk_pixels=float((fn[j]+fp[j])*n),no_proto_pixels=float((an[j]+ap[j])*n))
        queues0,shared=queues(sp,sc,em,bool(model))
        for arm in set(r['arm'] for r in queues0):
            qq=[r for r in queues0 if r['arm']==arm]
            require(len(qq)==ceil(.2*len(sc)) and len({r['ROI_id'] for r in qq})==len(qq) and [r['ROI_id'] for r in qq if r['exploration']]==[r['ROI_id'] for r in shared],sp+' quota')
        all_scores.extend(sc);all_queues.extend(queues0);all_shared.extend(shared)
        models[sp]=dict(support=sup,support_sha256=sig(sup),teacher_sha256=teacherset()[sp]['sha256'],model=model,no_prototype=nop,
            status='completed' if model else 'awaiting_support_calibration',folds=fs,calibration_diagnostic='weighted training residuals on OOF teacher features')
        files.append(jwrite(spdir/'ridge.json',models[sp],True));files.append(npz(spdir/'prototype.npz',prototypes=full))
        print('risk',sp,len(sc),len(fs),flush=True)
    write_parquet(out/'scores_frozen.parquet',all_scores);write_parquet(out/'selected_rois.parquet',all_queues)
    write_parquet(out/'oof_features_targets.parquet',all_oof);table(out/'support_oof_folds.csv',fold_records);table(out/'shared_exploration.csv',all_shared)
    body=dict(universe=artifact(universe),config=artifact(WORK/'configs/e3.yaml'),selection_code=digest(Path(__file__)),support_only_calibration=True,
      inputs='valid_mask, originales K16 predictions, image-only features; labels from support fold only',files={p.relative_to(out).as_posix():digest(p) for p in files+[out/n for n in ('scores_frozen.parquet','selected_rois.parquet','oof_features_targets.parquet','support_oof_folds.csv','shared_exploration.csv')]})
    jwrite(out/'freeze.json',body,True)
    return note_complete(out,'crossfit-score-select',[out/'freeze.json'],unique_roi=len(all_scores),oof_rows=len(all_oof),fold_fits=len(set(r['run_id'] for r in fold_records)))
