"""Synthetic unit/integration fixture only; never used as Moscow observations."""
import tempfile, unittest
from pathlib import Path
import geopandas as gpd
import numpy as np
import shapely as sh
import yaml
from scipy.sparse import load_npz
from src.data_loader import point_categories,line_categories,area_categories
from src.preprocessing import sparse_neighbors,build_grid,prepare
from src.validate import validate

ROOT=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
    def test_tags(self):
        self.assertIn('parking',point_categories({'amenity':'bicycle_parking'}))
        self.assertNotIn('parking',point_categories({'amenity':'bicycle_parking','access':'private'}))
        self.assertIn('residential',point_categories({'building':'apartments'}))
        self.assertIn('metro_mcc',point_categories({'railway':'station','station':'subway'}))
        self.assertIn('rail',point_categories({'railway':'station'}))
        self.assertIn('cycling',line_categories({'highway':'residential','cycleway:right':'lane'}))
        self.assertNotIn('walking',line_categories({'highway':'motorway'}))
        self.assertIn('water',area_categories({'natural':'water'}))
    def test_sparse(self):
        a=np.array([[0,0],[3,4],[20,20]])
        m=sparse_neighbors(a,a,5).toarray()
        np.testing.assert_array_equal(m,[[1,1,0],[1,1,0],[0,0,1]])
    def test_grid(self):
        b=sh.box(0,0,501,499); g=build_grid(b,250)
        self.assertAlmostEqual(g.area_m2.sum(),b.area)
        self.assertTrue(g.cell_id.is_unique)
    def test_pipeline(self):
        cfg=yaml.safe_load((ROOT/'config.yaml').read_text()); crs=cfg['spatial']['crs']
        p=gpd.GeoSeries([sh.Point(37.6176,55.7558)],crs=4326).to_crs(crs).iloc[0]; x,y=p.x,p.y
        with tempfile.TemporaryDirectory() as tmp:
            gp=Path(tmp)/'raw.gpkg'; out=Path(tmp)/'processed'
            def write(cat,geoms):
                gpd.GeoDataFrame({'osm_id':[str(i+1) for i in range(len(geoms))],'osm_type':['way']*len(geoms),'name':['']*len(geoms),'capacity':['']*len(geoms)},geometry=geoms,crs=crs).to_file(gp,layer=cat)
            write('boundary',[sh.box(x-1000,y-1000,x+1000,y+1000)])
            write('parking',[sh.Point(x-500,y)])
            write('residential',[sh.box(x+i,y+j,x+i+10,y+j+10) for i in (-600,-300,0,300,600) for j in (-400,0,400)])
            write('metro_mcc',[sh.Point(x+10,y+10)])
            write('walking',[sh.LineString([(x-900,y+j),(x+900,y+j)]) for j in (-600,-300,0,300,600)])
            write('cycling',[sh.LineString([(x-900,y),(x+900,y)])])
            write('water',[sh.box(x+200,y+200,x+400,y+400)])
            write('restricted',[sh.box(x-800,y-800,x-700,y-700)])
            write('motorway',[sh.LineString([(x+850,y-900),(x+850,y+900)])])
            m=prepare(gp,out,cfg,smoke=True); report=validate(out,cfg)
            self.assertEqual(report['status'],'passed'); self.assertGreater(m['candidates'],0)
            self.assertEqual(load_npz(out/'coverage_R300.npz').shape,(m['candidates'],m['demand_points']))
if __name__=='__main__': unittest.main()
