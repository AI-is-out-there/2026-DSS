"""Deterministic spatial preparation; no optimization or fabricated observations."""
from pathlib import Path
import json
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely as sh
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix, save_npz
from .data_loader import POINT_CATS, LINE_CATS, AREA_CATS


def xy(g):
    return np.column_stack((sh.get_x(g),sh.get_y(g)))


def nearest_distance(points, targets):
    if not len(targets): return np.full(len(points),np.inf)
    return cKDTree(targets).query(points)[0]


def line_parts(geoms):
    out=[]
    for g in geoms:
        if g.geom_type=='LineString': out.append(g)
        elif g.geom_type in ('MultiLineString','GeometryCollection'): out.extend(line_parts(g.geoms))
    return np.asarray(out,dtype=object)


def area_parts(geoms):
    out=[]
    for g in geoms:
        if g.geom_type=='Polygon': out.append(g)
        elif g.geom_type in ('MultiPolygon','GeometryCollection'): out.extend(area_parts(g.geoms))
    return np.asarray(out,dtype=object)


def line_distance(points, lines):
    out=np.full(len(points),np.inf)
    if len(points) and len(lines):
        idx,dist=sh.STRtree(lines).query_nearest(points,all_matches=False,return_distance=True)
        out[idx[0]]=dist
    return out


def sparse_neighbors(a,b,r):
    """Rows=a, cols=b; values 1, exact Euclidean distance <= r."""
    if not len(a) or not len(b): return csr_matrix((len(a),len(b)),dtype=np.uint8)
    coo=cKDTree(a).sparse_distance_matrix(cKDTree(b),r,output_type='coo_matrix')
    return csr_matrix((np.ones(coo.nnz,dtype=np.uint8),(coo.row,coo.col)),shape=coo.shape)


def build_grid(boundary,size):
    xmin,ymin,xmax,ymax=boundary.bounds
    ix=np.arange(np.floor(xmin/size),np.ceil(xmax/size),dtype=int)
    iy=np.arange(np.floor(ymin/size),np.ceil(ymax/size),dtype=int)
    i,j=np.meshgrid(ix,iy,indexing='xy'); i=i.ravel(); j=j.ravel()
    boxes=sh.box(i*size,j*size,(i+1)*size,(j+1)*size)
    sh.prepare(boundary)
    keep=sh.intersects(boundary,boxes); i=i[keep]; j=j[keep]; boxes=boxes[keep]
    crossing=~sh.covers(boundary,boxes); boxes[crossing]=sh.intersection(boxes[crossing],boundary)
    keep=sh.area(boxes)>0; i=i[keep]; j=j[keep]; boxes=boxes[keep]
    return gpd.GeoDataFrame({'cell_id':[f'g{x}_{y}' for x,y in zip(i,j)],'ix':i,'iy':j,'area_m2':sh.area(boxes)},geometry=boxes)


def point_frame(layer):
    f=layer.copy(); f.geometry=f.geometry.representative_point(); return f


def normalize(x,q):
    positive=x[x>0]; cap=float(np.quantile(positive,q)) if len(positive) else 0.
    return (np.clip(x/cap,0,1) if cap else np.zeros(len(x))),cap


def no_intersection(points,geoms,predicate='intersects',distance=None):
    ok=np.ones(len(points),dtype=bool)
    if len(points) and len(geoms):
        kwargs={} if distance is None else {'distance':distance}
        idx=sh.STRtree(geoms).query(points,predicate=predicate,**kwargs)
        ok[idx[0]]=False
    return ok


def choose_candidates(layers, points, demand_xy, parking_xy, boundary, cfg):
    walk=line_parts(layers['walking'].geometry.array)
    if not len(walk): raise ValueError('No walking line geometry')
    tree=sh.STRtree(walk)
    records=[]; arrays=[]
    # POI candidates snapped to a walking line within 100 m.
    for cat in ('metro_mcc','rail','bus_stop','education','shopping','office','park','sport','public_space'):
        f=points[cat].sort_values(['osm_type','osm_id'])
        if f.empty: continue
        p=np.asarray(f.geometry.array)
        idx=tree.query_nearest(p,max_distance=cfg['snap_max_m'],all_matches=False)
        snapped=sh.line_interpolate_point(walk[idx[1]],sh.line_locate_point(walk[idx[1]],p[idx[0]]))
        arrays.extend(snapped)
        ids=(f.osm_type.astype(str)+':'+f.osm_id.astype(str)).to_numpy()
        records.extend((cat,ids[k]) for k in idx[0])
    # Add midpoints of equal-length intervals, not a random sample.
    for line in walk:
        n=max(1,int(np.ceil(line.length/cfg['walk_sample_m'])))
        arrays.extend(sh.line_interpolate_point(line,(np.arange(n)+0.5)/n,normalized=True))
        records.extend([('walking','')]*n)
    geom=np.asarray(arrays,dtype=object); coords=xy(geom)
    df=pd.DataFrame(records,columns=['source_category','source_osm_id']); df['x']=coords[:,0]; df['y']=coords[:,1]
    ok=sh.covers(boundary,geom)&(nearest_distance(coords,demand_xy)<=cfg['demand_support_m'])
    ok &= nearest_distance(coords,parking_xy)>=cfg['existing_exclusion_m']
    for cat in ('water','restricted'): ok &= no_intersection(geom,area_parts(layers[cat].geometry.array))
    ok &= no_intersection(geom,line_parts(layers['motorway'].geometry.array),'dwithin',cfg['motorway_buffer_m'])
    df=df[ok].copy()
    priority={cat:i for i,cat in enumerate(('metro_mcc','rail','bus_stop','education','shopping','office','park','sport','public_space','walking'))}
    df['priority']=df.source_category.map(priority)
    df['bx']=np.floor(df.x/cfg['candidate_bin_m']).astype(int); df['by']=np.floor(df.y/cfg['candidate_bin_m']).astype(int)
    df=df.sort_values(['priority','bx','by','x','y','source_osm_id']).drop_duplicates(['bx','by']).reset_index(drop=True)
    # Enforce actual separation between all candidates, including adjacent bins.
    coords=df[['x','y']].to_numpy(); blocked=np.zeros(len(df),bool); selected=[]
    if len(df):
        tree=cKDTree(coords)
        for k in range(len(df)):
            if blocked[k]: continue
            selected.append(k)
            near=np.asarray(tree.query_ball_point(coords[k],cfg['candidate_min_m']),dtype=int)
            near=near[np.linalg.norm(coords[near]-coords[k],axis=1)<cfg['candidate_min_m']]
            blocked[near]=True
    df=df.iloc[selected].drop(columns=['priority','bx','by']).reset_index(drop=True)
    df.insert(0,'candidate_id',[f'c{k:06d}' for k in range(len(df))])
    return df


def add_lonlat(df,crs):
    p=gpd.GeoSeries(gpd.points_from_xy(df.x,df.y),crs=crs).to_crs(4326)
    df['lon']=p.x.to_numpy(); df['lat']=p.y.to_numpy()


def prepare(raw_gpkg,out,config,smoke=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    cfg=config['spatial']; crs=cfg['crs']; radii=sorted(set(config['experiment']['R_values']+[config['experiment']['R']]))
    boundary=gpd.read_file(raw_gpkg,layer='boundary').to_crs(crs).geometry.union_all()
    if smoke:
        # A fixed 4×4 km central-Moscow rectangle, intersected with actual boundary.
        p=gpd.GeoSeries([sh.Point(37.6176,55.7558)],crs=4326).to_crs(crs).iloc[0]
        boundary=boundary.intersection(sh.box(p.x-2000,p.y-2000,p.x+2000,p.y+2000))
    else:
        km2=boundary.area/1e6
        if not 2000<km2<3500: raise ValueError(f'Unexpected federal-city boundary area: {km2:.1f} km²; inspect source')
    layers={}; available=set(gpd.list_layers(raw_gpkg).name)
    for cat in POINT_CATS+LINE_CATS+AREA_CATS:
        if cat in available:
            f=gpd.read_file(raw_gpkg,layer=cat).to_crs(crs)
            if smoke: f=f[f.intersects(boundary)].copy(); f.geometry=sh.intersection(f.geometry.array,boundary)
            f=f[~f.geometry.is_empty].copy()
        else: f=gpd.GeoDataFrame(columns=['osm_type','osm_id','name','capacity','geometry'],geometry='geometry',crs=crs)
        layers[cat]=f
    missing=[c for c in ('parking','residential','walking','cycling') if layers[c].empty]
    if missing: raise ValueError(f'Essential categories empty: {missing}')
    points={c:point_frame(layers[c]) for c in POINT_CATS}
    grid=build_grid(boundary,cfg['cell_m']).set_crs(crs); size=cfg['cell_m']
    keys={(int(x),int(y)):k for k,(x,y) in enumerate(zip(grid.ix,grid.iy))}
    for cat,f in points.items():
        coords=xy(f.geometry.array); cells=np.floor(coords/size).astype(int)
        ids=[keys.get(tuple(c),-1) for c in cells]
        # Handle exact grid-boundary points where the floor cell has zero area.
        for k in [k for k,v in enumerate(ids) if v<0]:
            hits=grid.sindex.query(f.geometry.iloc[k],predicate='intersects')
            if len(hits): ids[k]=int(min(hits))
        valid=np.asarray(ids,dtype=int); valid=valid[valid>=0]
        grid['n_'+cat]=np.bincount(valid,minlength=len(grid))
    grid['w']=sum(float(w)*grid['n_'+cat] for cat,w in config['weights'].items())
    grid['poi_count']=sum(grid['n_'+c] for c in ('education','shopping','office','park','sport','public_space'))
    centers=grid.geometry.representative_point(); grid['x']=centers.x; grid['y']=centers.y
    parking=points['parking'].sort_values(['osm_type','osm_id']).copy(); parking['x']=parking.geometry.x; parking['y']=parking.geometry.y
    park_xy=parking[['x','y']].to_numpy(); add_lonlat(parking,crs)
    grid_xy=grid[['x','y']].to_numpy(); grid['nearest_parking_m']=nearest_distance(grid_xy,park_xy)
    demand=grid.loc[grid.w>0,['cell_id','x','y','w','nearest_parking_m']].copy().reset_index(drop=True)
    if demand.empty: raise ValueError('No positive demand cells')
    demand.insert(0,'demand_id',demand.cell_id); add_lonlat(demand,crs)
    dxy=demand[['x','y']].to_numpy(); weights=demand.w.to_numpy(float)
    cand=choose_candidates(layers,points,dxy,park_xy,boundary,cfg)
    if cand.empty: raise ValueError('No eligible candidates')
    cxy=cand[['x','y']].to_numpy(); cp=sh.points(cxy); add_lonlat(cand,crs)
    # Keep fixed local demand neighborhood; recompute gap for each coverage radius.
    local=sparse_neighbors(cxy,dxy,cfg['feature_radius_m']); local_w=np.asarray(local@weights).ravel()
    cand['local_demand_weight']=local_w; cand['Demand'],cap=normalize(local_w,cfg['normalization_quantile'])
    cand['Transit']=0.; grid['Transit']=0.
    for cat,w in config['transit_weights'].items():
        target=xy(points[cat].geometry.array)
        for frame,coords in ((cand,cxy),(grid,grid_xy)):
            dist=nearest_distance(coords,target); frame['Transit']+=w*np.exp(-dist/cfg['transit_decay_m'])
            if frame is cand: frame['dist_'+cat+'_m']=np.where(np.isfinite(dist),dist,np.nan)
    lines=line_parts(layers['cycling'].geometry.array)
    if not len(lines): raise ValueError('No cycling line geometry')
    cand['dist_cycling_m']=line_distance(cp,lines); cand['Cycling']=np.exp(-cand.dist_cycling_m/cfg['cycling_decay_m'])
    grid['Cycling']=np.exp(-line_distance(sh.points(grid_xy),lines)/cfg['cycling_decay_m'])
    grid_local=sparse_neighbors(grid_xy,dxy,cfg['feature_radius_m']); grid_w=np.asarray(grid_local@weights).ravel()
    grid['Demand']=np.clip(grid_w/cap,0,1) if cap else 0.
    cand['dist_parking_m']=nearest_distance(cxy,park_xy)
    for r in radii:
        covered=demand.nearest_parking_m.to_numpy()<=r
        demand[f'covered_existing_{r}']=covered.astype(int)
        for frame,mat,total in ((cand,local,local_w),(grid,grid_local,grid_w)):
            uncovered=np.asarray(mat@(weights*~covered)).ravel()
            frame[f'ParkingGap_{r}']=np.divide(uncovered,total,out=np.zeros_like(total),where=total>0)
        grid[f'covered_existing_{r}']=(grid.nearest_parking_m<=r).astype(int)
        save_npz(out/f'coverage_R{r}.npz',sparse_neighbors(cxy,dxy,r),compressed=True)
    r=config['experiment']['R']; cand['ParkingGap']=cand[f'ParkingGap_{r}']; grid['ParkingGap']=grid[f'ParkingGap_{r}']
    save_npz(out/'candidate_conflicts.npz',sparse_neighbors(cxy,cxy,config['experiment']['min_new_distance_m']),compressed=True)
    cand.to_csv(out/'candidates.csv',index=False); demand.to_csv(out/'demand_points.csv',index=False)
    parking.drop(columns='geometry').to_csv(out/'existing_parking.csv',index=False)
    grid.drop(columns='geometry').to_csv(out/'grid.csv',index=False)
    dest=out/'map_layers.gpkg'; dest.unlink(missing_ok=True)
    gpd.GeoDataFrame({'scope':['smoke' if smoke else 'Moscow federal city']},geometry=[boundary],crs=crs).to_file(dest,layer='boundary')
    grid.to_file(dest,layer='grid'); gpd.GeoDataFrame(cand,geometry=gpd.points_from_xy(cand.x,cand.y),crs=crs).to_file(dest,layer='candidates')
    parking.to_file(dest,layer='existing_parking'); layers['cycling'].to_file(dest,layer='cycling')
    meta={'scope':'smoke central 4x4km' if smoke else 'Moscow federal city, OSM relation 102269','area_km2':boundary.area/1e6,'crs':crs,'cell_m':size,'counts':{c:len(f) for c,f in layers.items()},'grid_cells':len(grid),'demand_points':len(demand),'candidates':len(cand),'total_demand_weight':float(weights.sum()),'demand_cap':cap,'coverage_radii_m':radii,'baseline_weighted_coverage':{str(r):float(weights[demand[f'covered_existing_{r}'].astype(bool)].sum()/weights.sum()) for r in radii},'distance_model':'Euclidean; no routing; conflict matrix includes diagonal and <= threshold','empty_categories':[c for c,f in layers.items() if f.empty]}
    (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)); return meta
