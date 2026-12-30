import unittest
import numpy as np
from sklearn.metrics import average_precision_score
from exointelligence.scaling import scale_views
from check_followup import weighted_ap


class ScalingTests(unittest.TestCase):
    def setUp(self):
        self.view = np.array([[[0,0,-.01,0,0],[1,1,1,1,1]],
                              [[0,1,1e6,0,0],[1,1,1,1,1]]],float)

    def test_independent_scales(self):
        x,y = self.view, self.view[:1]
        alone = scale_views([y,y],[.01])[0]
        both = scale_views([x,x],[.01,.02])[0]
        np.testing.assert_array_equal(both[0][:1],alone[0])
        self.assertAlmostEqual(both[0][0,0,2],-1.)
        self.assertEqual(both[1][1,0,2],5.)
        self.assertEqual(x[1,0,2],1e6)

    def test_empty_mask_and_floor(self):
        x = self.view*0
        x[:,0] = np.nan
        views,scales = scale_views([x,x],[0,0])
        self.assertTrue((scales==1e-6).all())
        self.assertTrue((views[0]==0).all())

    def test_mask_and_sign(self):
        x = self.view
        x[0,1,1] = 0
        x[0,0,1] = 500
        views,_ = scale_views([x,x],[-.01,.02])
        self.assertAlmostEqual(views[0][0,0,2],-1.)
        self.assertEqual(views[0][0,0,1],0.)
        np.testing.assert_array_equal(x[:,1],views[1][:,1])

    def test_bad_values(self):
        x = self.view
        with self.assertRaises(ValueError):
            scale_views([x,x],[np.nan,1])
        x[0,0,2] = np.inf
        with self.assertRaises(ValueError):
            scale_views([x,x],[1,1])

    def test_noise_floor(self):
        x = self.view[:1]
        x[0,0] = [.1,-.1,0,-.1,.1]
        _,scales = scale_views([x,x],[.001])
        self.assertAlmostEqual(scales[0],.14826,places=6)

    def test_ap_ties_and_weights(self):
        y = np.array([0,1,0,1])
        scores = np.array([1,1,.2,.3])
        weights = np.array([[1,1,1,1],[2,1,0,2],[0,0,1,2]])
        expected = [average_precision_score(y,scores,sample_weight=w) for w in weights]
        np.testing.assert_allclose(weighted_ap(y,scores,weights),expected)
