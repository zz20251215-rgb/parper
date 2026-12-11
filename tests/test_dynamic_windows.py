import unittest

import torch

from src.legacy.dynamic_windows import FIXED, SHIFTED, select_policy, window_scores


class DynamicWindowTests(unittest.TestCase):
    def test_greedy_windows_count_new_evidence_once(self):
        mass = torch.zeros(384, 512)
        mass[64, 130] = 9
        mass[320, 440] = 3
        selected, fallback = select_policy(mass, {'mode': 'shifted', 'count': 2})
        self.assertFalse(fallback)
        self.assertEqual(len(set(selected)), 2)
        for x, y in ((520, 256), (1760, 1280)):
            self.assertEqual(sum(a <= x < a+512 and b <= y < b+512 for a, b in selected), 1)
        coordinates = torch.tensor(SHIFTED)
        expected = torch.stack([mass[y//4:y//4+128, x//4:x//4+128].sum() for x, y in SHIFTED])
        torch.testing.assert_close(window_scores(mass, coordinates), expected)

    def test_grid_fallback_replaces_unprocessed_proposals(self):
        mass = torch.zeros(384, 512)
        policy = {'mode': 'dynamic', 'max_windows': 6, 'threshold': -1,
                  'weights': [0.] * 8, 'next_window_features': True, 'fallback_to_grid': True}
        selected, fallback = select_policy(mass, policy)
        self.assertTrue(fallback)
        self.assertEqual(selected, list(FIXED))
