# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test the tracking metrics of the scene result returned by PerceptionEvaluationManager."""

import tempfile
from test.util.dummy_object import make_dummy_data
from typing import Any
from typing import Dict
from typing import List
import unittest

from perception_eval.common.dataset import FrameGroundTruth
from perception_eval.common.schema import FrameID
from perception_eval.common.transform import HomogeneousMatrix
from perception_eval.config import PerceptionEvaluationConfig
from perception_eval.evaluation.matching import MatchingMode
from perception_eval.evaluation.metrics import MetricsScore
from perception_eval.evaluation.result.perception_frame_config import CriticalObjectFilterConfig
from perception_eval.evaluation.result.perception_frame_config import PerceptionPassFailConfig
from perception_eval.evaluation.result.perception_frame_result import PerceptionFrameResult
from perception_eval.manager import PerceptionEvaluationManager
from pyquaternion import Quaternion

TARGET_LABELS = ["car", "bicycle", "pedestrian", "motorbike"]


def _evaluation_config_dict() -> Dict[str, Any]:
    return {
        "evaluation_task": "tracking",
        "target_labels": TARGET_LABELS,
        "max_x_position": 102.4,
        "max_y_position": 102.4,
        "center_distance_thresholds": [[1.0, 1.0, 1.0, 1.0]],
        "center_distance_bev_thresholds": [[1.0, 1.0, 1.0, 1.0]],
        "plane_distance_thresholds": [2.0],
        "iou_2d_thresholds": [0.5, 0.5, 0.5, 0.5],
        "iou_3d_thresholds": [0.5, 0.5, 0.5, 0.5],
        "min_point_numbers": [0, 0, 0, 0],
        "label_prefix": "autoware",
        "merge_similar_labels": False,
    }


def _build_manager(root: str) -> PerceptionEvaluationManager:
    config = PerceptionEvaluationConfig(
        dataset_paths=[root],
        frame_id="base_link",
        result_root_directory=root,
        evaluation_config_dict=_evaluation_config_dict(),
        load_raw_data=False,
    )
    return PerceptionEvaluationManager(config, load_ground_truth=False)


def _run_scene(manager: PerceptionEvaluationManager, num_frames: int) -> List[PerceptionFrameResult]:
    """Add `num_frames` frames of the dummy data.

    In every frame the estimations & GTs are following (number represents the index)
        Estimation = 2
            (0): CAR, (1): BICYCLE
        GT = 4
            (0): CAR, (1): BICYCLE, (2): PEDESTRIAN, (3): MOTORBIKE
    Est[0] and Est[1] are at the position of GT[0] and GT[1] with another box size.
    -> CAR and BICYCLE have one estimation in every frame, it is TP for distance matching and FP for IoU matching.
    """
    critical = CriticalObjectFilterConfig(
        evaluator_config=manager.evaluator_config,
        target_labels=TARGET_LABELS,
        max_x_position_list=[100.0] * 4,
        max_y_position_list=[100.0] * 4,
    )
    pass_fail = PerceptionPassFailConfig(
        evaluator_config=manager.evaluator_config, target_labels=TARGET_LABELS, matching_threshold_list=[2.0] * 4
    )
    ego2map = HomogeneousMatrix((0.0, 0.0, 0.0), Quaternion(), src=FrameID.BASE_LINK, dst=FrameID.MAP)
    results = []
    for index in range(num_frames):
        estimated, ground_truth = make_dummy_data(use_unique_id=True)
        estimated = estimated[:2]
        frame_gt = FrameGroundTruth(
            unix_time=100 * (index + 1),
            frame_name=str(index),
            objects=ground_truth,
            transforms=[ego2map],
        )
        results.append(manager.add_frame_result(100 * (index + 1), frame_gt, estimated, critical, pass_fail))
    return results


class TestSceneTrackingMetrics(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_scene_result_counts_every_frame(self):
        """[summary]
        Test CLEAR of the scene result counts TP/FP of all frames, including the first one.

        test patterns:
            The scene has 1, 2 or 3 frames with the same objects (see `_run_scene`).
            For every matching mode, TP/FP of the scene must be the sum of the frame results,
            which is one TP or FP per frame for CAR and BICYCLE.
        """
        # patterns: (num_frames)
        patterns: List[int] = [1, 2, 3]
        for n, num_frames in enumerate(patterns):
            with self.subTest(f"Test scene tracking metrics: {n + 1}"):
                manager = _build_manager(self.tmpdir.name)
                frame_results = _run_scene(manager, num_frames)
                scene_score: MetricsScore = manager.get_scene_result()

                self.assertGreater(len(scene_score.tracking_scores), 0)
                for i, tracking_score in enumerate(scene_score.tracking_scores):
                    # clears are in the order of target labels: car, bicycle, pedestrian, motorbike
                    car, bicycle, pedestrian, motorbike = tracking_score.clears
                    self.assertEqual(car.tp + car.fp, num_frames)
                    self.assertEqual(bicycle.tp + bicycle.fp, num_frames)
                    self.assertEqual(pedestrian.tp + pedestrian.fp, 0.0)
                    self.assertEqual(motorbike.tp + motorbike.fp, 0.0)
                    if tracking_score.matching_mode == MatchingMode.CENTERDISTANCE:
                        # All GT of car and bicycle are tracked in every frame
                        self.assertEqual((car.tp, car.fp, car.id_switch), (num_frames, 0.0, 0))
                        self.assertEqual((bicycle.tp, bicycle.fp, bicycle.id_switch), (num_frames, 0.0, 0))
                        self.assertEqual(car.num_ground_truth, num_frames)
                        self.assertAlmostEqual(car.mota, 1.0)
                    elif tracking_score.matching_mode == MatchingMode.IOU3D:
                        self.assertEqual((car.tp, car.fp), (0.0, num_frames))

                    # Scene result is the sum of the frame results
                    for label_index, scene_clear in enumerate(tracking_score.clears):
                        frame_clears = [
                            frame.metrics_score.tracking_scores[i].clears[label_index] for frame in frame_results
                        ]
                        self.assertEqual(scene_clear.tp, sum(clear.tp for clear in frame_clears))
                        self.assertEqual(scene_clear.fp, sum(clear.fp for clear in frame_clears))


if __name__ == "__main__":
    unittest.main()
