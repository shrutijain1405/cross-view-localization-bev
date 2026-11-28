import unittest

import numpy as np
import torch

from aeromatch.utils.aerial_processing import AeroBEVNetWrapper
from aeromatch.utils.map_bounds import crop_status


class MapBoundaryTests(unittest.TestCase):
    def test_recorded_failure_reproduces_invalid_crop(self):
        status = crop_status([191.03648627332103, 4873.007762838776], [384, 384], [5992, 4984, 3])
        self.assertFalse(status['available'])
        self.assertEqual(status['bounds_xyxy'], [-1, 4681, 383, 5065])

    def test_exact_boundaries_are_available(self):
        for center in ([192, 192], [4984-192, 5992-192]):
            self.assertTrue(crop_status(center, [384, 384], [5992, 4984, 3])['available'])

    def test_each_boundary_and_fully_outside(self):
        for center in ([191, 300], [4800, 300], [300, 191], [300, 5801], [-1000, 300], [9000, 300]):
            with self.subTest(center=center):
                self.assertFalse(crop_status(center, [384, 384], [5992, 4984, 3])['available'])

    def test_invalid_geometry_fails_explicitly(self):
        for center in ([np.nan, 3], [4, np.inf]):
            with self.assertRaises(ValueError):
                crop_status(center, [384, 384], [5992, 4984, 3])

    def test_extractor_rejects_negative_slice_and_preserves_valid_pixels(self):
        aerial = AeroBEVNetWrapper.__new__(AeroBEVNetWrapper)
        torch.nn.Module.__init__(aerial)
        aerial.img = np.arange(128*128*3, dtype=np.uint8).reshape(128, 128, 3)
        aerial.crop_size = [64, 64]
        self.assertIsNone(aerial.extract_chip_img_loc(31, 64, 0, 'map', None))
        actual = aerial.extract_chip_img_loc(32, 64, 0, 'map', None)
        np.testing.assert_array_equal(actual, aerial.img[32:96, 0:64])


if __name__ == '__main__':
    unittest.main()
