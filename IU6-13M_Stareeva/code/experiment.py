"""ECG beat classification on MIT-BIH 1.0.0.
Run: python code/experiment.py --data PATH_TO_EXTRACTED_DATABASE.
"""
from pathlib import Path
import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
FS=360; N=256; PRE=90

def read_mit_record(folder, rec):
    """Decode the original MIT-BIH format 212 and MIT annotations."""
    lines=(folder/f'{rec}.hea').read_text().splitlines()
    name, channels, fs, length=lines[0].split()[:4]
    assert name==rec and int(channels)==2 and int(fs)==FS
    fields=[line.split() for line in lines[1:3]]
    assert all(f[1]=='212' for f in fields)
    b=np.fromfile(folder/f'{rec}.dat',dtype=np.uint8).reshape(-1,3).astype(np.int32)
    values=np.column_stack((b[:,0]+((b[:,1]&15)<<8),b[:,2]+((b[:,1]&240)<<4)))
    values=(values+2048)%4096-2048
    assert len(values)==int(length)
    for i,f in enumerate(fields):
        assert values[0,i]==int(f[5])
        assert (int(values[:,i].sum())-int(f[6]))%65536==0
    lead=[f[-1] for f in fields].index('MLII')
    f=fields[lead]; signal=(values[:,lead]-int(f[4]))/float(f[2])
    signal[values[:,lead]==-2048]=np.nan
    words=np.fromfile(folder/f'{rec}.atr',dtype='<u2'); i=0; t=0; beats=[]
    while i<len(words):
        word=int(words[i]); i+=1
        if word==0: break
        kind,delta=word>>10,word&1023
        if kind==59:
            skip=(int(words[i])<<16)|int(words[i+1]); i+=2
            t+=skip if skip<2**31 else skip-2**32
        elif kind==63:
            i+=(delta+1)//2
        elif kind in (60,61,62):
            continue
        else:
            t+=delta
            if kind in (1,5): # NORMAL (N), PVC (V)
                beats.append((t,int(kind==5)))
    assert all(0<=t<len(signal) for t,_ in beats)
    return signal,np.asarray(beats,dtype=int).reshape(-1,2)


def mitbih(folder):
    folder=Path(folder)
    if not (folder/'RECORDS').exists():
        folder=folder/'mit-bih-arrhythmia-database-1.0.0'
    records=(folder/'RECORDS').read_text().split()
    X=[]; y=[]; groups=[]; counts={}; source_counts={}
    for rec in records:
        if rec in {'102','104','107','217'}: continue
        signal,beats=read_mit_record(folder,rec)
        rng=np.random.default_rng(2026+int(rec)); indices=[]
        source_counts[rec]=[int((beats[:,1]==c).sum()) for c in (0,1)]
        for cls in (0,1):
            eligible=np.flatnonzero(beats[:,1]==cls)
            indices.extend(rng.choice(eligible,size=min(400,len(eligible)),replace=False).tolist())
        n0=len(y)
        for i in sorted(indices):
            center,label=beats[i]
            if center<PRE or center+N-PRE>len(signal): continue
            x=signal[center-PRE:center+N-PRE]
            if np.isfinite(x).all():
                X.append(x); y.append(int(label)); groups.append('201/202' if rec in {'201','202'} else rec)
        counts[rec]=[y[n0:].count(c) for c in (0,1)]
    return np.asarray(X),np.asarray(y),np.asarray(groups),counts,source_counts

def preprocess(X):
    return X-np.median(X,axis=1,keepdims=True)

def haar_features(X):
    a=X.copy(); bands=[]
    for _ in range(4):
        d=(a[:,::2]-a[:,1::2])/np.sqrt(2)
        a=(a[:,::2]+a[:,1::2])/np.sqrt(2)
        bands.append(d)
    out=[]
    for b in [a]+bands[::-1]:
        for block in np.split(b,4,axis=1):
            out.extend([np.sqrt(np.mean(block**2,axis=1)),np.max(np.abs(block),axis=1),block.mean(axis=1)])
    return np.column_stack(out) # 5 subbands * 4 blocks * 3 summaries = 60

def run(X,y,groups,seed):
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(X,y,groups))
    assert not set(groups[tr])&set(groups[te]); assert len(np.unique(y[tr]))==len(np.unique(y[te]))==2
    raw=preprocess(X); wave=haar_features(raw)
    rawsc=StandardScaler().fit(raw[tr]); wsc=StandardScaler().fit(wave[tr]); R=rawsc.transform(raw); W=wsc.transform(wave)
    pca=PCA(n_components=.95,svd_solver='full').fit(W[tr]); P=pca.transform(W)
    rows={}; preds={}
    for name,F in [('ЭКГ',R),('DWT',W),('DWT + PCA',P)]:
        model=SVC(C=1,kernel='rbf',gamma='scale',class_weight='balanced',cache_size=512)
        model.fit(F[tr],y[tr]); pred=model.predict(F[te]); preds[name]=pred
        print(f'seed={seed}: {name} F1={f1_score(y[te],pred):.4f}',flush=True)
        rows[name]={'accuracy':accuracy_score(y[te],pred),'precision':precision_score(y[te],pred,zero_division=0),'recall':recall_score(y[te],pred,zero_division=0),'f1':f1_score(y[te],pred,zero_division=0),'cm':confusion_matrix(y[te],pred,labels=[0,1]).tolist(),'dim':F.shape[1]}
    return rows,(tr,te,raw,W,P,pca,preds)

def main(data_dir):
    X,y,groups,counts,source_counts=mitbih(data_dir)
    real=True; figdir=ROOT/'figures'; figdir.mkdir(exist_ok=True)
    print(f'MIT-BIH: {len(y)} beats, {int(y.sum())} V, {len(np.unique(groups))} groups',flush=True)
    runs=[]; splits=[]
    for seed in [42,43,44,45,46]:
        r,details=run(X,y,groups,seed); runs.append(r)
        if seed==42: first=details
        tr,te=details[:2]
        splits.append(dict(seed=seed,train_n=len(tr),test_n=len(te),train_groups=sorted(set(groups[tr])),test_groups=sorted(set(groups[te])),test_positive=int(y[te].sum())))
    summary={name:{metric:[float(np.mean([r[name][metric] for r in runs])),float(np.std([r[name][metric] for r in runs],ddof=1))] for metric in ['accuracy','precision','recall','f1']} for name in runs[0]}
    tr,te,raw,W,P,pca,preds=first
    data={'mode':'MIT-BIH' if real else 'synthetic','samples':len(y),'groups':len(np.unique(groups)),'positive':int(y.sum()),'test_n':len(te),'test_positive':int(y[te].sum()),'train_groups':len(np.unique(groups[tr])),'test_groups':len(np.unique(groups[te])),'pca_dim':P.shape[1],'pca_variance':float(pca.explained_variance_ratio_.sum()),'runs':runs,'summary':summary,'pca_dims':[r['DWT + PCA']['dim'] for r in runs], 'pca_first_two':pca.explained_variance_ratio_[:2].tolist(), 'records':counts, 'source_counts':source_counts, 'splits':splits}
    (ROOT/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)); print(json.dumps({k:v for k,v in data.items() if k!='runs'},ensure_ascii=False,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#23384A','xtick.color':'#23384A','ytick.color':'#23384A'})
    cols=['#117C83','#C65B43']; labels=['Обычное','V-подобное' if not real else 'V']
    t=(np.arange(N)-PRE)/FS*1000
    fig,ax=plt.subplots(figsize=(7.1,3.8))
    for k in (0,1):
        idx=te[y[te]==k][:20]; ax.plot(t,raw[idx].T,color=cols[k],alpha=.10,lw=.8); ax.plot(t,raw[idx].mean(0),color=cols[k],lw=2.4,label=labels[k]+' (среднее 20)')
    ax.axvline(0,color='#9CAAB5',ls='--',lw=1); ax.set(xlabel='Время относительно центра, мс',ylabel='Амплитуда, усл. ед.' if not real else 'Амплитуда, мВ'); ax.legend(frameon=False,fontsize=10); fig.tight_layout(); fig.savefig(figdir/'signals.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.3,4))
    for k in (0,1):
        a=P[te][y[te]==k]; ax.scatter(a[:,0],a[:,1],s=12,alpha=.42,c=cols[k],label=labels[k])
    ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(figdir/'pca.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.4,3.5)); names=list(summary); means=[summary[n]['f1'][0] for n in names]; sd=[summary[n]['f1'][1] for n in names]; ax.bar(names,means,yerr=sd,capsize=4,color=['#7895AA','#117C83','#50788E']); ax.set(ylim=(0,1.12),ylabel='F1 для класса V'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    for i,m in enumerate(means): ax.text(i,m+sd[i]+.035,f'{m:.3f}',ha='center',weight='bold')
    fig.tight_layout(); fig.savefig(figdir/'results.png',dpi=180); plt.close(fig)
    # First split confusion matrix for DWT, chosen as predeclared representation (not test selection).
    cm=np.array(runs[0]['DWT']['cm']); fig,ax=plt.subplots(figsize=(4.5,3.6)); im=ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['N','V'],yticklabels=['N','V'],xlabel='Предсказание',ylabel='Истинный класс');
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=20,color='white' if cm[i,j]>cm.max()/2 else '#153448')
    fig.tight_layout(); fig.savefig(figdir/'cm.png',dpi=180); plt.close(fig)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True,help='Extracted MIT-BIH directory'); main(ap.parse_args().data)
