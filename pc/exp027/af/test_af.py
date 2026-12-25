"""Offline format and device checks. No synthetic data is exported."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_af as af


def fixture():
    d = dict(code=af.version(),paths=af.paths,device=dict(godot='4.7.2-stable (official)',
             os='macOS',device='Apple M4',driver='metal'),phases=[],edge=[])
    for k in range(6):
        for i in range(8*9):
            for j in range(16):
                d['phases'].append([1.,float(bool(j&2)),float(bool(j&8))])
            for j in range(32):
                d['edge'].append([1.,float(min(1,max(0,.5+(j-15.5)/(1<<k))))])
    return d


class Acceptance(unittest.TestCase):
    def test_round_trip(self):
        a = fixture()
        self.assertEqual(af.verify(a,'mac'),af.digest(a))
        with self.assertRaises(ValueError):
            af.verify(a,'pc')

    def test_wrong_driver(self):
        a = fixture()
        a['device']['driver']='vulkan'
        with self.assertRaises(ValueError):
            af.verify(a,'mac')

    def test_missing_edge(self):
        a = fixture()
        a['edge'].pop()
        with self.assertRaises(ValueError):
            af.verify(a,'mac')

    def test_wrong_mapping(self):
        a = fixture()
        a['phases'][2][1]=0.
        with self.assertRaises(ValueError):
            af.verify(a,'mac')

    def test_wrong_width(self):
        a = fixture()
        a['edge'][4*72*32+16][1]=1.
        with self.assertRaises(ValueError):
            af.verify(a,'mac')

    def test_keep_negative_findings(self):
        a = fixture()
        a['phases'][16*9*2][0]=0.
        self.assertEqual(af.verify(a,'mac'),af.digest(a))


if __name__=='__main__':
    unittest.main()
