"""Download a single authoritative regional extract; classify OSM objects."""
from pathlib import Path
import hashlib, json, re, time
from collections import Counter
from datetime import datetime, timezone
import requests
import geopandas as gpd
import shapely as sh
from shapely import wkb
from shapely.geometry import Point

POINT_CATS = ('parking','residential','metro_mcc','rail','bus_stop','education','shopping','office','park','sport','public_space')
LINE_CATS = ('cycling','walking','motorway')
AREA_CATS = ('water','restricted')
RES = {'apartments','residential','house','detached','semidetached_house','terrace','dormitory','bungalow','cabin','static_caravan'}
BLOCKED = {'private','no','customers','permit','military'}

def digest(path, algorithm='sha256'):
    h=hashlib.new(algorithm)
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def download(raw, cfg, local=None):
    raw=Path(raw); raw.mkdir(parents=True,exist_ok=True)
    path=raw/'moscow.osm.pbf'; meta=raw/'source.json'
    if local:
        p=Path(local).resolve()
        if not p.is_file(): raise FileNotFoundError(p)
        return p, {'source':str(p),'sha256':digest(p),'snapshot_timestamp':None,'origin':'user-supplied; verify scope and date'}
    if path.exists():
        if not meta.exists(): raise RuntimeError('Cached PBF has no source.json; pass --pbf explicitly or remove the unverified cache.')
        m=json.loads(meta.read_text()); actual=digest(path)
        if actual!=m['sha256']: raise RuntimeError('Cached PBF SHA256 mismatch')
        return path,m
    s=requests.Session(); s.headers['User-Agent']='moscow-bike-parking-dss/1.0 (academic regional OSM extract)'
    tmp=path.with_suffix('.part'); last=None
    for attempt in range(3):
        try:
            r=s.get(cfg['checksum_url'],timeout=(15,60)); r.raise_for_status()
            expected=re.search(r'\b[a-fA-F0-9]{32}\b',r.text).group(0).lower()
            state=s.get(cfg['state_url'],timeout=(15,60)); state.raise_for_status()
            with s.get(cfg['url'],stream=True,timeout=(15,120)) as r:
                r.raise_for_status()
                with tmp.open('wb') as f:
                    for chunk in r.iter_content(1024*1024): f.write(chunk)
            if digest(tmp,'md5')!=expected: raise ValueError('Provider MD5 mismatch (possibly daily update); retry')
            check=s.get(cfg['checksum_url'],timeout=(15,60)); check.raise_for_status()
            if expected not in check.text.lower(): raise ValueError('Provider snapshot changed during download')
            m={'source':cfg['url'],'downloaded_utc':datetime.now(timezone.utc).isoformat(),'snapshot_timestamp':state.text.strip(),'md5':expected,'sha256':digest(tmp),'bytes':tmp.stat().st_size,'license':'ODbL 1.0','attribution':'© OpenStreetMap contributors'}
            tmp.replace(path); meta.write_text(json.dumps(m,ensure_ascii=False,indent=2)); return path,m
        except (requests.RequestException,ValueError,AttributeError,OSError) as exc:
            last=exc; tmp.unlink(missing_ok=True)
            if attempt<2: time.sleep(2**attempt)
    raise RuntimeError(f'PBF download failed after 3 attempts: {last}')

def point_categories(t):
    a=t.get('amenity'); b=t.get('building'); rail=t.get('railway'); pt=t.get('public_transport'); leisure=t.get('leisure'); out=[]
    if a=='bicycle_parking' and t.get('access') not in BLOCKED: out.append('parking')
    if b in RES or (b not in (None,'no') and t.get('building:use') in RES): out.append('residential')
    station=rail in ('station','halt') or pt=='station'
    # МЦК may be mapped as railway=station; explicit metro/light rail tags/name identify it when available.
    if station and (t.get('station') in ('subway','light_rail') or t.get('subway')=='yes' or any(k in (t.get('network','')+' '+t.get('name','')+' '+t.get('operator','')).lower() for k in ('мцк','московское центральное кольцо','moscow central circle'))): out.append('metro_mcc')
    elif station and (rail in ('station','halt') or t.get('train')=='yes'): out.append('rail')
    if t.get('highway')=='bus_stop' or (pt=='platform' and (t.get('bus')=='yes' or t.get('tram')=='yes' or t.get('trolleybus')=='yes')) or rail=='tram_stop': out.append('bus_stop')
    if a in ('university','college'): out.append('education')
    if t.get('shop') in ('mall','department_store') or b in ('mall','retail') and t.get('shop')=='mall': out.append('shopping')
    if b=='office' or t.get('office') not in (None,'no','vacant'): out.append('office')
    if leisure in ('park','garden'): out.append('park')
    if leisure in ('sports_centre','stadium','fitness_centre','pitch','track','swimming_pool'): out.append('sport')
    if t.get('place')=='square' or a=='community_centre': out.append('public_space')
    return out

def line_categories(t):
    h=t.get('highway'); out=[]
    if h in ('motorway','motorway_link','trunk','trunk_link'): out.append('motorway')
    if t.get('access') in BLOCKED: return out
    cycle={'lane','track','opposite_lane','opposite_track','shared_lane','share_busway'}
    if h and t.get('bicycle')!='no' and (h=='cycleway' or h in ('path','footway') and t.get('bicycle')=='designated' or any(t.get(k) in cycle for k in ('cycleway','cycleway:left','cycleway:right','cycleway:both'))): out.append('cycling')
    if h in {'footway','pedestrian','path','living_street','residential','service','steps','track','unclassified','tertiary','secondary','primary','cycleway'} and t.get('foot') not in BLOCKED and (h!='cycleway' or t.get('foot') in ('yes','designated','permissive')) and t.get('service') not in ('driveway','parking_aisle') and t.get('tunnel') not in ('yes','building_passage'):
        out.append('walking')
    return out

def area_categories(t):
    out=[]
    if t.get('natural')=='water' or t.get('waterway')=='riverbank' or t.get('landuse') in ('reservoir','basin'): out.append('water')
    if t.get('landuse') in ('military','industrial','construction','railway') or t.get('military') not in (None,'no') or t.get('access') in BLOCKED: out.append('restricted')
    return out

def extract(pbf, out, relation_id):
    import osmium
    rows=[]; boundary=[]; failed=Counter(); factory=osmium.geom.WKBFactory()
    def add(cats,kind,oid,t,g):
        if g.is_empty: return
        for cat in cats:
            rows.append({'category':cat,'osm_type':kind,'osm_id':str(oid),'name':t.get('name',''),'capacity':t.get('capacity','') if cat=='parking' else '', 'geometry':g})
    def geom(fn,o,label):
        try: return wkb.loads(fn(o),hex=True)
        except (osmium.InvalidLocationError,RuntimeError,ValueError,sh.errors.GEOSException): failed[label]+=1; return None
    class Handler(osmium.SimpleHandler):
        def node(self,n):
            t=dict(n.tags); cats=point_categories(t)
            if cats and n.location.valid(): add(cats,'node',n.id,t,Point(n.location.lon,n.location.lat))
        def way(self,w):
            t=dict(w.tags); cats=line_categories(t)
            # Non-closed ways may represent parking/platforms etc.; closed ways handled by area callback.
            pc=point_categories(t) if not w.is_closed() or t.get('area')=='no' else []
            if cats or pc:
                g=geom(factory.create_linestring,w,'way')
                if g is not None:
                    add(cats,'way',w.id,t,g); add(pc,'way',w.id,t,g)
        def area(self,a):
            t=dict(a.tags); oid=a.orig_id(); kind='way' if a.from_way() else 'relation'
            target=kind=='relation' and oid==relation_id
            cats=point_categories(t)+area_categories(t)
            if target or cats:
                g=geom(factory.create_multipolygon,a,'area')
                if g is not None:
                    if target:
                        if t.get('boundary')!='administrative' or t.get('admin_level')!='4': raise ValueError('Unexpected boundary tags')
                        boundary.append(g)
                    add(cats,kind,oid,t,g)
    Handler().apply_file(str(pbf),locations=True,idx='flex_mem')
    if not boundary: raise RuntimeError(f'Administrative relation {relation_id} not assembled from PBF. Obtain a complete regional extract; do not substitute a bounding box.')
    b=sh.make_valid(sh.union_all(boundary)); parts=[g for g in sh.get_parts(b) if g.geom_type in ('Polygon','MultiPolygon')]; b=sh.union_all(parts)
    if b.is_empty: raise RuntimeError('Empty polygonal Moscow boundary')
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    gdf=gpd.GeoDataFrame(rows,geometry='geometry',crs=4326).drop_duplicates(['category','osm_type','osm_id'])
    gdf.geometry=sh.make_valid(gdf.geometry.array)
    sh.prepare(b)
    gdf=gdf[sh.intersects(b,gdf.geometry.array)].copy()
    crossing=~sh.covers(b,gdf.geometry.array)
    gdf.loc[crossing,'geometry']=sh.intersection(gdf.loc[crossing,'geometry'].array,b)
    gdf=gdf[~gdf.geometry.is_empty].copy()
    # Mixed source geometry is supported by GeoPackage; keep original feature shapes for audits.
    dest=out/'osm_layers.gpkg'; dest.unlink(missing_ok=True)
    gpd.GeoDataFrame({'osm_id':[str(relation_id)]},geometry=[b],crs=4326).to_file(dest,layer='boundary',driver='GPKG')
    for cat in POINT_CATS+LINE_CATS+AREA_CATS:
        sub=gdf[gdf.category==cat]
        if len(sub): sub.to_file(dest,layer=cat,driver='GPKG')
    stats={'counts':{c:int((gdf.category==c).sum()) for c in POINT_CATS+LINE_CATS+AREA_CATS},'geometry_errors':dict(failed),'boundary_relation':relation_id}
    (out/'extraction.json').write_text(json.dumps(stats,indent=2))
    return stats
