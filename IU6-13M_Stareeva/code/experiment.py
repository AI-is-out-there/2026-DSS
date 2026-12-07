"""Educational ECG beat classification; synthetic default, optional PhysioNet MIT-BIH.
No clinical validation. Run from any directory: python code/experiment.py [--real].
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

def synthetic(seed=2026):
    rng=np.random.default_rng(seed); t=(np.arange(N)-PRE)/FS
    X=[]; y=[]; groups=[]
    def g(c,w): return np.exp(-.5*((t-c)/w)**2)
    for subject in range(60):
        gain=rng.uniform(.65,1.35); width=rng.uniform(.011,.026); shape=rng.uniform(.7,1.3); _ = rng.uniform(.75,.95)
        for beat in range(60):
            v=int(rng.random()<.20); shift=rng.normal(0,.009); w=width*rng.uniform(.78,1.24)
            if v: w*=rng.uniform(1.25,2.1)
            # Overlapping shapes, including some wide normal and narrow ectopic-like beats.
            qrs=(-.16*g(shift-.024,w*.6)+shape*g(shift,w)-.28*g(shift+.031,w*.8))
            p=(.11 if not v else .025)*g(-.15+shift,.025)
            tw=(.24 if not v else -.08)*g(.23+shift,.065)
            if v: qrs-=rng.uniform(.05,.40)*g(shift+.045,w*1.1)
            if rng.random()<.12: tw*= -1
            baseline=rng.uniform(.03,.18)*np.sin(2*np.pi*rng.uniform(.3,1.1)*t+rng.uniform(0,6.28))
            noise=rng.normal(0,rng.uniform(.025,.105),N)+rng.uniform(0,.035)*np.sin(2*np.pi*50*t+rng.uniform(0,6.28))
            x=gain*(p+qrs+tw)+baseline+noise
            X.append(x); y.append(v); groups.append(subject)
    return np.array(X),np.array(y),np.array(groups)

def mitbih():
    import wfdb
    records=wfdb.get_record_list('mitdb')
    X=[]; y=[]; groups=[]
    for rec in records:
        if rec in {'102','104','107','217'}: continue # paced recordings excluded
        r=wfdb.rdrecord(rec,pn_dir='mitdb'); a=wfdb.rdann(rec,'atr',pn_dir='mitdb')
        if 'MLII' not in r.sig_name or r.fs!=FS: continue
        s=r.p_signal[:,r.sig_name.index('MLII')]
        rng=np.random.default_rng(2026+int(rec))
        indices=[]
        for cls in ('N','V'):
            eligible=np.flatnonzero(np.asarray(a.symbol)==cls)
            indices.extend(rng.choice(eligible,size=min(400,len(eligible)),replace=False).tolist())
        for i in sorted(indices):
            center,label=a.sample[i],a.symbol[i]
            if label not in {'N','V'} or center<PRE or center+N-PRE>len(s): continue
            x=s[center-PRE:center+N-PRE]
            if np.isfinite(x).all():
                X.append(x); y.append(int(label=='V')); groups.append('201/202' if rec in {'201','202'} else rec)
    return np.asarray(X),np.asarray(y),np.asarray(groups)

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
        rows[name]={'accuracy':accuracy_score(y[te],pred),'precision':precision_score(y[te],pred,zero_division=0),'recall':recall_score(y[te],pred,zero_division=0),'f1':f1_score(y[te],pred,zero_division=0),'cm':confusion_matrix(y[te],pred,labels=[0,1]).tolist(),'dim':F.shape[1]}
    return rows,(tr,te,raw,W,P,pca,preds)

def main(real=False):
    X,y,groups=mitbih() if real else synthetic(); figdir=ROOT/('figures_real' if real else 'figures'); figdir.mkdir(exist_ok=True)
    runs=[]
    for seed in [42,43,44,45,46]:
        r,details=run(X,y,groups,seed); runs.append(r)
        if seed==42: first=details
    summary={name:{metric:[float(np.mean([r[name][metric] for r in runs])),float(np.std([r[name][metric] for r in runs],ddof=1))] for metric in ['accuracy','precision','recall','f1']} for name in runs[0]}
    tr,te,raw,W,P,pca,preds=first
    data={'mode':'MIT-BIH' if real else 'synthetic','samples':len(y),'groups':len(np.unique(groups)),'positive':int(y.sum()),'test_n':len(te),'test_positive':int(y[te].sum()),'train_groups':len(np.unique(groups[tr])),'test_groups':len(np.unique(groups[te])),'pca_dim':P.shape[1],'pca_variance':float(pca.explained_variance_ratio_.sum()),'runs':runs,'summary':summary,'pca_dims':[r['DWT + PCA']['dim'] for r in runs]}
    (ROOT/('results_real.json' if real else 'results.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2)); print(json.dumps({k:v for k,v in data.items() if k!='runs'},ensure_ascii=False,indent=2))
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
    ap=argparse.ArgumentParser(); ap.add_argument('--real',action='store_true'); main(ap.parse_args().real)
