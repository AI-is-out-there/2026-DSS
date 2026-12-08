from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.spatial import cKDTree
from .preprocessing import sparse_neighbors


def validate(out,config):
    out=Path(out); meta=json.loads((out/'metadata.json').read_text())
    c=pd.read_csv(out/'candidates.csv',dtype={'candidate_id':str,'source_osm_id':str})
    d=pd.read_csv(out/'demand_points.csv',dtype={'demand_id':str})
    p=pd.read_csv(out/'existing_parking.csv',dtype={'osm_id':str})
    grid=pd.read_csv(out/'grid.csv',dtype={'cell_id':str})
    def check(cond,msg):
        if not cond: raise ValueError(msg)
    for f,id_col in ((c,'candidate_id'),(d,'demand_id'),(grid,'cell_id')):
        check(len(f)>0 and f[id_col].is_unique,'Empty or duplicate '+id_col)
        check(np.isfinite(f[['x','y']]).all().all(),'Invalid coordinates')
    check((d.w>0).all() and np.isfinite(d.w).all(),'Invalid demand weights')
    check(np.isclose(d.w.sum(),grid.w.sum()),'Demand/grid weights inconsistent')
    check(len(c)==meta['candidates'] and len(d)==meta['demand_points'],'Metadata counts mismatch')
    for f in (c,grid):
        x=f[['Demand','Transit','Cycling','ParkingGap']].to_numpy(); check(np.isfinite(x).all() and (x>=-1e-10).all() and (x<=1+1e-10).all(),'Feature outside [0,1]')
    cxy=c[['x','y']].to_numpy(); dxy=d[['x','y']].to_numpy(); pxy=p[['x','y']].to_numpy()
    check(len(p)>0,'No existing parking')
    if len(c)>1: check(cKDTree(cxy).query(cxy,k=2)[0][:,1].min()>=config['spatial']['candidate_min_m']-1e-6,'Candidates too close')
    check(cKDTree(pxy).query(cxy)[0].min()>=config['spatial']['existing_exclusion_m']-1e-6,'Candidate too close to parking')
    distances=cKDTree(pxy).query(dxy)[0]; check(np.allclose(distances,d.nearest_parking_m),'Nearest-parking distance mismatch')
    prev=None; demand_tree=cKDTree(dxy)
    for r in meta['coverage_radii_m']:
        m=load_npz(out/f'coverage_R{r}.npz').tocsr(); check(m.shape==(len(c),len(d)) and (m.data==1).all(),'Coverage matrix invalid')
        check(np.array_equal(distances<=r,d[f'covered_existing_{r}'].astype(bool)),'Baseline coverage mismatch')
        # Independent check on deterministic sample of rows.
        for k in np.unique(np.linspace(0,len(c)-1,min(20,len(c)),dtype=int)):
            expected=set(demand_tree.query_ball_point(cxy[k],r)); check(set(m[k].indices)==expected,'Incorrect coverage row')
        if prev is not None: check(prev.multiply(m).nnz==prev.nnz,'Coverage not monotonic in R')
        prev=m
    conflicts=load_npz(out/'candidate_conflicts.npz').tocsr(); expected=sparse_neighbors(cxy,cxy,config['experiment']['min_new_distance_m'])
    check(conflicts.shape==(len(c),len(c)) and (conflicts!=expected).nnz==0,'Conflict matrix invalid')
    report={'status':'passed','scope':meta['scope'],'candidates':len(c),'demand_points':len(d),'existing_parking':len(p),'coverage_matrices':meta['coverage_radii_m']}
    (out/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)); return report
