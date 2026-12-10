"""Entry point for data preparation only."""
import argparse, json, hashlib
from pathlib import Path
import yaml
from src.data_loader import download, extract
from src.preprocessing import prepare
from src.validate import validate

ROOT=Path(__file__).resolve().parent

def file_hash(*paths):
    return hashlib.sha256(b''.join((ROOT/path).read_bytes() for path in paths)).hexdigest()

def spatial_config(cfg):
    experiment=cfg['experiment']
    return {
        **{name:cfg[name] for name in ('spatial','weights','transit_weights')},
        'R':experiment['R'],
        'radii':sorted(set(experiment['R_values']) | {experiment['R']}),
        'min_new_distance_m':experiment['min_new_distance_m'],
    }

def preparation_key(cfg, smoke, sha256):
    return {
        'raw': {
            'sha256':sha256,
            'boundary_relation':cfg['source']['boundary_relation'],
            'code_hash':file_hash('src/data_loader.py'),
        },
        'config':spatial_config(cfg),
        'smoke':smoke,
        'code_hash':file_hash('src/preprocessing.py','src/validate.py'),
    }

def cache_matches(out, cfg, smoke):
    required=['grid.csv','candidates.csv','demand_points.csv','existing_parking.csv',
              'candidate_conflicts.npz','map_layers.gpkg','metadata.json','validation.json',
              'source.json','run_manifest.json']
    required += [f'coverage_R{r}.npz' for r in spatial_config(cfg)['radii']]
    if not all((out/name).is_file() for name in required):
        return False
    try:
        def read(name):
            return json.loads((out/name).read_text())
        source=read('source.json')
        return (
            read('validation.json')['status']=='passed'
            and read('run_manifest.json')==preparation_key(cfg,smoke,source['sha256'])
            and bool(source.get('origin') or source.get('source')==cfg['source']['url'])
        )
    except (OSError,ValueError,KeyError,TypeError):
        return False

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pbf',type=Path,help='Use a pre-downloaded complete Moscow PBF')
    p.add_argument('--smoke',action='store_true',help='Central 4×4 km subset, separate output')
    p.add_argument('--force',action='store_true',help='Rebuild derived files (never redownload cached PBF)')
    a=p.parse_args(); cfg=yaml.safe_load((ROOT/'config.yaml').read_text())
    raw=ROOT/'data/raw'; out=ROOT/'data'/('smoke' if a.smoke else 'processed'); out.mkdir(parents=True,exist_ok=True)
    pbf,meta=download(raw,cfg['source'],a.pbf)
    print('PBF:',pbf,flush=True)
    run_key=preparation_key(cfg,a.smoke,meta['sha256']); key=run_key['raw']
    manifest=raw/'extraction_manifest.json'; gpkg=raw/'osm_layers.gpkg'
    if a.force or not gpkg.exists() or not manifest.exists() or json.loads(manifest.read_text())!=key:
        manifest.unlink(missing_ok=True); print('Extracting OSM layers...',flush=True)
        print(extract(pbf,raw,cfg['source']['boundary_relation']),flush=True); manifest.write_text(json.dumps(key))
    run=out/'run_manifest.json'
    if a.force or not cache_matches(out,cfg,a.smoke) or json.loads(run.read_text())!=run_key:
        run.unlink(missing_ok=True); print('Computing spatial model and sparse matrices...',flush=True)
        prepare(gpkg,out,cfg,a.smoke)
    (out/'source.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    report=validate(out,cfg); run.write_text(json.dumps(run_key,ensure_ascii=False,indent=2)); print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
