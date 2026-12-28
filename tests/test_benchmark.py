import hashlib
import json
import unittest
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from astropy.io import fits
from sklearn.impute import SimpleImputer
from scipy.spatial import cKDTree
from exointelligence.features import (btjd, phase_fold, transit_indices, binned_view, period_epoch_match,
                                       read_photometry, verify_fits_bytes, SCALAR_COLUMNS)
from exointelligence.evaluation import MonotoneCalibration,threshold_at_fpr,metrics,bootstrap_ap
from exointelligence.neural import CandidateCNN,predict
from fit_development import at_precision

ROOT=Path(__file__).resolve().parent.parent
CFG=json.loads((ROOT/'benchmark.json').read_text())


class ScientificTests(unittest.TestCase):
    def test_time(self):
        t=np.array([1325.,1326.])
        np.testing.assert_array_equal(btjd(t,2457000,"TDB"),t)
        np.testing.assert_array_equal(btjd(t+2457000,0,"TDB"),t)
        with self.assertRaises(ValueError):btjd(t,2457000,"UTC")
    def test_observed_cycles(self):
        time=np.arange(100,110,.01)
        inside,cycles,obs=transit_indices(time,2,0,.2,3)
        self.assertEqual(len(obs),6)
        self.assertTrue(inside.any())
        _,_,absent=transit_indices(np.array([1.,1.1,3.,3.1]),2,0,.1,1)
        self.assertEqual(len(absent),0)
    def test_phase_and_occupancy(self):
        np.testing.assert_allclose(phase_fold(np.array([100,101,102]),2,0),[0,-.5,0])
        v=binned_view(np.array([0.]),np.array([.9]),5,.5)
        self.assertEqual(v[1].sum(),1);self.assertAlmostEqual(v[0,2],-.1)
    def test_search_recovery_predicate(self):
        self.assertTrue(period_epoch_match(2,100,.1,2.001,104.01))
        self.assertFalse(period_epoch_match(2,100,.1,1,100))
        self.assertFalse(period_epoch_match(2,100,.1,2,100.5))
    def test_missing_and_invalid_product(self):
        with self.assertRaises(FileNotFoundError):read_photometry('/no/such/product.fits',1,1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.fits';fits.HDUList([fits.PrimaryHDU(),fits.BinTableHDU()]).writeto(p)
            with self.assertRaises(ValueError):read_photometry(p,1,1)
    def test_schema(self):
        self.assertFalse({'SDE','SNR','FAP','score','label','binary_label','target_id','gaia','tce_prad','tce_max_mult_ev','fold'}&set(SCALAR_COLUMNS))
    def test_selected_groups(self):
        d=pd.read_csv(ROOT/'data/frozen_groups.csv',dtype={'gaia':str})
        self.assertFalse(d.uid.duplicated().any());self.assertFalse(d.target_id.duplicated().any())
        self.assertTrue(all(r.fold in CFG['split_folds'][r.split] for r in d.itertuples()))
        self.assertTrue(np.array_equal(d.binary_label,d.label.isin(CFG['positive_labels'])))
        self.assertTrue(d.label.isin(CFG['positive_labels']+CFG['negative_labels']).all())
        self.assertFalse(set(d.target_id)&set(pd.read_csv(ROOT/'data/pilot_excluded.csv').target_id))
        self.assertFalse(d.gaia.dropna().duplicated().any())
        ra,dec=np.radians(d.ra),np.radians(d.dec)
        xyz=np.column_stack([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
        self.assertFalse(cKDTree(xyz).query_pairs(2*np.sin(np.radians(CFG['alias_radius_arcsec']/3600)/2)))
    def test_frozen_configuration(self):
        for line in (ROOT/'BENCHMARK_FREEZE.tsv').read_text().splitlines()[1:]:
            digest,path=line.split('\t')
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),digest,path)
    def test_imputation(self):
        x=SimpleImputer(strategy='median').fit([[1.],[3.]])
        self.assertEqual(x.transform([[np.nan],[100.]])[0,0],2)


class MetricsTests(unittest.TestCase):
    def test_metric(self):
        r=metrics([0,0,1,1],[.1,.8,.7,.9],[.1,.8,.7,.9],.9)
        self.assertEqual(r['confusion_matrix'],[[1,1],[0,2]])
        self.assertAlmostEqual(r['AP'],(1+2/3)/2)
        self.assertAlmostEqual(r['ROC_AUC'],.75)
    def test_threshold(self):
        raw=np.array([.1,.8],dtype=np.float32)
        self.assertGreater(threshold_at_fpr(raw,[1,0],0),float(raw.max()))
        self.assertIsNone(at_precision([.9,.8,.7],[0,1,1],.95))
        self.assertEqual(at_precision([.9,.8,.7],[1,1,0],.95),.8)
    def test_calibration(self):
        x=np.array([-.5,-.1,.1,.5]);m=MonotoneCalibration().fit(x,np.array([0,0,1,1]))
        self.assertTrue(np.all(np.diff(m.predict(x))>0))
    def test_paired_draws(self):
        r=bootstrap_ap([0,0,1,1],{'a':[0,0,1,1],'b':[0,0,1,1]},[1,2,3,4],30,42)
        self.assertEqual(r['paired_AP_difference_CI95']['b minus a'],[0.,0.])
    def test_bn(self):
        torch.manual_seed(42);m=CandidateCNN();g,l,s=torch.randn(3,2,201),torch.randn(3,2,61),torch.empty(3,0)
        before=m.global_tower.layers[1].running_mean.clone()
        np.testing.assert_allclose(predict(m,g,l,s)[:1],predict(m,g[:1],l[:1],s[:1]),rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(before,m.global_tower.layers[1].running_mean)


if __name__=='__main__':unittest.main()
