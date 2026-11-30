import unittest

import torch

from duel_unified_train import AimCalibration


class UnifiedAimTest(unittest.TestCase):
    def test_correction_uses_signed_center_and_releases_on_low_confidence(self):
        model = AimCalibration()
        with torch.no_grad():
            model.scale.copy_(torch.tensor([1., 1.]))
            model.vertical_offset.fill_(0.)
            result = model(torch.tensor([[.1, -.1, .08, .5], [-.1, .1, .08, .5], [.1, .1, .08, .1]]))
        torch.testing.assert_close(result, torch.tensor([[10., -8.], [-10., 8.], [0., 0.]]))


if __name__ == "__main__":
    unittest.main()
