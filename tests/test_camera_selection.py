import unittest

import numpy as np

from scripts.stage1.evaluate_camera_selection import calibrate_threshold, selected_cameras, selection_metrics


class CameraSelectionTests(unittest.TestCase):
    def test_threshold_allows_empty_frames_and_caps_tied_candidates(self):
        scores = np.array([[1.0] * 12, [-1.0] * 12])
        selected = selected_cameras(scores, 0.0)
        self.assertEqual(np.flatnonzero(selected[0]).tolist(), [0, 1, 2, 3, 4])
        self.assertFalse(selected[1].any())

    def test_frame_error_is_the_sum_and_single_miss_is_also_reported(self):
        truth = np.zeros((2, 12), dtype=bool)
        truth[:, 0] = True
        selected = np.zeros_like(truth)
        selected[0, 1] = True
        metrics = selection_metrics(selected, truth)
        self.assertEqual(metrics['passing_frames'], 1)
        self.assertEqual(metrics['fully_missed_positive_frames'], 2)
        self.assertEqual(metrics['false_positives'], 1)
        self.assertEqual(metrics['false_negatives'], 2)

    def test_calibration_prefers_fewer_missed_positive_frames_when_passes_tie(self):
        truth = np.zeros((2, 12), dtype=bool)
        truth[0, 0] = True
        scores = np.full((2, 12), -1.0)
        scores[0, 0] = 1.0
        calibrated = calibrate_threshold(scores, truth)
        self.assertEqual(calibrated['passing_frames'], 2)
        self.assertEqual(calibrated['fully_missed_positive_frames'], 0)
        self.assertEqual(calibrated['false_positives'], 0)
        np.testing.assert_array_equal(selected_cameras(scores, calibrated['threshold']), truth)


if __name__ == '__main__':
    unittest.main()
