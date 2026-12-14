import unittest
from unittest.mock import patch

import torch

from model import LorentzGeometryMixin, RetrievalModel


class ProductGeometryTests(unittest.TestCase):
    def setUp(self):
        self.geometry = LorentzGeometryMixin()

    def test_distance_is_mean_over_trees(self):
        tree_distances = torch.tensor([[1.0, 2.0, 6.0], [3.0, 4.0, 5.0]])
        with patch.object(self.geometry, "lorentz_distance", return_value=tree_distances):
            result = self.geometry.product_distance(None, None, None)
        torch.testing.assert_close(result, tree_distances.mean(dim=-1))

    def test_angle_score_uses_mean_angle(self):
        tree_angles = torch.tensor([[0.0, 1.0], [0.2, 0.8]])
        with patch.object(self.geometry, "product_exterior_angle", return_value=tree_angles):
            result = self.geometry.product_angle_score(None, None, None)
        torch.testing.assert_close(result, torch.cos(tree_angles.mean(dim=-1)))

    def test_retrieval_model_train_and_eval(self):
        torch.manual_seed(0)
        model = RetrievalModel(
            d_model=16,
            d_txt=16,
            d_pcd=16,
            n_head=4,
            num_layers=1,
            num_factors=4,
        )
        txt = torch.randn(2, 3, 16)
        pcd = torch.randn(2, 4, 16)
        txt_mask = torch.ones(2, 3, dtype=torch.bool)

        model.train()
        loss = model(txt, pcd, text_mask=txt_mask, pc_indices=torch.arange(2))
        self.assertTrue(torch.isfinite(loss).item())

        model.eval()
        with torch.no_grad():
            scores = model(txt, pcd, text_mask=txt_mask)
        self.assertEqual(scores.shape, (2, 2))
        self.assertTrue(torch.isfinite(scores).all().item())


if __name__ == "__main__":
    unittest.main()
