import unittest, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import replication as r

class Replication(unittest.TestCase):
    def test_manifest(self):
        self.assertGreater(r.checksum(),40)
    def test_folds(self):
        self.assertEqual(r.drift(),0)
    def test_vectors_and_native_slides(self):
        self.assertEqual(r.artwork(),3)
    def test_terrestrial_paired_bootstrap(self):
        self.assertEqual(r.cpu()[-1][2],358)
    def test_gpu_intervals(self):
        self.assertEqual(len(r.gpu())*5,80)
    def test_aerial_intervals(self):
        self.assertEqual(r.aerial()[1][3],4623586)
    def test_state_partition(self):
        d=r.frame('african_cpu_state_decomposition.csv')
        a=r.frame('african_cpu_outer_animal_all_scores.csv')
        p=a[(a.stratum=='pooled')&(a.status=='primary')].set_index(['cohort','unit']).sort_index()
        g=d.groupby(['cohort','unit'])
        self.assertTrue(g.size().index.equals(p.index))
        r.close(g.n_origins.sum(),p.n_origins)
        r.close(g.contribution_nats.sum(),p.aligned_minus_mlp_nats)

