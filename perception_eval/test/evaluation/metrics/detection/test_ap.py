# Copyright 2025 TIER IV, Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from cmath import isclose
import math
from test.util.dummy_object import make_dummy_data
from test.util.object_diff import DiffTranslation
from test.util.object_diff import DiffYaw
from typing import List
from typing import Tuple
import unittest

import numpy as np
from perception_eval.common import DynamicObject
from perception_eval.common.evaluation_task import EvaluationTask
from perception_eval.common.label import AutowareLabel
from perception_eval.evaluation.matching import MatchingMode
from perception_eval.evaluation.matching.objects_filter import divide_objects_to_num
from perception_eval.evaluation.metrics.detection.ap import Ap
from perception_eval.evaluation.metrics.detection.tp_metrics import TPMetricsAp
from perception_eval.evaluation.metrics.detection.tp_metrics import TPMetricsAph
from perception_eval.evaluation.metrics.metrics_score_config import MetricsScoreConfig
from perception_eval.evaluation.result.object_result import DynamicObjectWithPerceptionResult
from perception_eval.evaluation.result.object_result_matching import NuscenesObjectMatcher
from perception_eval.util.debug import get_objects_with_difference


class AnswerAP:
    """Answer class to compare AP result.

    Attributes:
        self.ap (float)
        self.tp_list (List[float])
        self.fp_list (List[float])
        self.precision_list (List[float])
        self.recall_list (List[float])
        self.max_precision_list (List[float])
        self.max_precision_recall_list (List[float])
    """

    def __init__(
        self,
        ap: float,
        tp_list: List[float],
        fp_list: List[float],
        precision_list: List[float],
        recall_list: List[float],
    ) -> None:
        """[summary]
        Args:
            ap (float)
            tp_list (List[float])
            fp_list (List[float])
            precision_list (List[float])
            recall_list (List[float])

        """
        assert len(tp_list) == len(
            fp_list
        ), f"length of TP/FP list must be same, but got {len(tp_list)} and {len(fp_list)}"
        assert len(precision_list) == len(
            recall_list
        ), f"length of precision/recall list must be same, but got {len(precision_list)} and {len(recall_list)}"

        self.ap: float = ap
        self.tp_list: List[float] = tp_list
        self.fp_list: List[float] = fp_list
        self.precision_list: List[float] = precision_list
        self.recall_list: List[float] = recall_list

    @classmethod
    def from_ap(cls, ap: Ap) -> AnswerAP:
        """[summary]
        Generate AnswerAP class from AP.

        Args:
            ap (AP)

        Returns:
            AnswerAP
        """
        precision_list, recall_list = ap.get_precision_recall()

        return AnswerAP(
            ap.ap,
            ap.tp_list,
            ap.fp_list,
            precision_list,
            recall_list,
        )

    def __eq__(self, other: AnswerAP) -> bool:
        return (
            isclose(self.ap, other.ap)
            and np.allclose(self.tp_list, other.tp_list)
            and np.allclose(self.fp_list, other.fp_list)
            and np.allclose(self.precision_list, other.precision_list)
            and np.allclose(self.recall_list, other.recall_list)
        )

    def __str__(self) -> str:
        str_: str = "\n("
        str_ += f"ap: {self.ap}, "
        str_ += f"tp_list: {self.tp_list}, "
        str_ += f"fp_list: {self.fp_list}, "
        str_ += f"precision_list: {self.precision_list}, "
        str_ += f"recall_list: {self.recall_list}, "
        str_ += ")"
        return str_


class TestAp(unittest.TestCase):
    def setUp(self):
        self.dummy_estimated_objects, self.dummy_ground_truth_objects = make_dummy_data()
        self.evaluation_task: EvaluationTask = EvaluationTask.DETECTION
        self.target_labels: List[AutowareLabel] = [
            AutowareLabel.CAR,
            AutowareLabel.BICYCLE,
            AutowareLabel.PEDESTRIAN,
            AutowareLabel.MOTORBIKE,
        ]

        # Define common AnswerAPs
        self.answer_tp_full = AnswerAP(
            ap=0.9938271604938275,
            tp_list=[1.0, 1.0],
            fp_list=[0.0, 1.0],
            precision_list=[1.0, 0.5],
            recall_list=[1.0, 1.0],
        )
        self.answer_fp_full = AnswerAP(
            ap=0.0,
            tp_list=[0.0, 0.0],
            fp_list=[1.0, 2.0],
            precision_list=[0.0, 0.0],
            recall_list=[0.0, 0.0],
        )
        self.answer_aph_yaw_pi_2 = AnswerAP(
            ap=0.43621399176954734,
            tp_list=[0.5, 0.5],
            fp_list=[0.0, 1.0],
            precision_list=[1.0, 0.3333333333333333],
            recall_list=[0.5, 0.5],
        )
        self.answer_aph_yaw_pi = AnswerAP(
            ap=0.0,
            tp_list=[0.0, 0.0],
            fp_list=[0.0, 1.0],
            precision_list=[0.0, 0.0],
            recall_list=[0.0, 0.0],
        )
        self.answer_aph_yaw_pi_4 = AnswerAP(
            ap=0.715167548500882,
            tp_list=[0.75, 0.75],
            fp_list=[0.0, 1.0],
            precision_list=[1.0, 0.42857142857142855],
            recall_list=[0.75, 0.75],
        )
        self.answer_partial_yaw_3_pi_4 = AnswerAP(
            ap=0.1567901234567901,
            tp_list=[0.25, 0.25],
            fp_list=[0.0, 1.0],
            precision_list=[1.0, 0.2],
            recall_list=[0.25, 0.25],
        )

    def _get_common_translation_patterns(self):
        return [
            (DiffTranslation((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), self.answer_tp_full, self.answer_tp_full),
            (DiffTranslation((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), self.answer_fp_full, self.answer_fp_full),
        ]

    def _get_common_yaw_patterns(self):
        return [
            (DiffYaw(0.0, 0.0), self.answer_tp_full, self.answer_tp_full),
            (DiffYaw(math.pi / 2.0, 0.0), self.answer_tp_full, self.answer_aph_yaw_pi_2),
            (DiffYaw(-math.pi / 2.0, 0.0), self.answer_tp_full, self.answer_aph_yaw_pi_2),
            (DiffYaw(math.pi, 0.0), self.answer_tp_full, self.answer_aph_yaw_pi),
            (DiffYaw(-math.pi, 0.0), self.answer_tp_full, self.answer_aph_yaw_pi),
            (DiffYaw(math.pi / 4.0, 0.0), self.answer_tp_full, self.answer_aph_yaw_pi_4),
            (DiffYaw(-math.pi / 4.0, 0.0), self.answer_tp_full, self.answer_aph_yaw_pi_4),
            (DiffYaw(3 * math.pi / 4.0, 0.0), self.answer_tp_full, self.answer_partial_yaw_3_pi_4),
            (DiffYaw(-3 * math.pi / 4.0, 0.0), self.answer_tp_full, self.answer_partial_yaw_3_pi_4),
        ]

    def _evaluate_ap_aph_for_label(
        self,
        estimated_objects: List[DynamicObject],
        ground_truth_objects: List[DynamicObject],
        label: AutowareLabel,
        matching_mode: MatchingMode,
        matching_threshold: float,
    ) -> Tuple[Ap, Ap]:
        metrics_config = MetricsScoreConfig(
            evaluation_task="detection",
            target_labels=self.target_labels,
            center_distance_thresholds=[matching_threshold],
            center_distance_bev_thresholds=[matching_threshold],
            iou_2d_thresholds=[matching_threshold],
            iou_3d_thresholds=[matching_threshold],
            plane_distance_thresholds=[matching_threshold],
        )
        matcher = NuscenesObjectMatcher(
            evaluation_task=self.evaluation_task,
            metrics_config=metrics_config,
        )
        nuscene_object_results = matcher.match(
            estimated_objects=estimated_objects,
            ground_truth_objects=ground_truth_objects,
        )

        num_gt_dict = divide_objects_to_num(ground_truth_objects, self.target_labels)

        result = nuscene_object_results[matching_mode][label][matching_threshold]
        num_gt = num_gt_dict[label]

        ap = Ap(
            tp_metrics=TPMetricsAp(),
            object_results=result,
            num_ground_truth=num_gt,
            target_label=label,
            matching_mode=matching_mode,
            matching_threshold=matching_threshold,
        )
        aph = Ap(
            tp_metrics=TPMetricsAph(),
            object_results=result,
            num_ground_truth=num_gt,
            target_label=label,
            matching_mode=matching_mode,
            matching_threshold=matching_threshold,
        )
        return ap, aph

    # Test center distance
    def test_ap_center_distance_translation_difference(self):
        """[summary]
        Test AP and APH with center distance matching for translation difference.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Given diff_distance, check if ap and aph are almost correct.
        """
        patterns = self._get_common_translation_patterns()

        for n, (diff_trans, ans_ap, ans_aph) in enumerate(patterns):
            with self.subTest(f"Test AP and APH with center distance matching for translation difference: {n + 1}"):
                est_objs = get_objects_with_difference(self.dummy_estimated_objects, diff_trans.diff_estimated, 0.0)
                gt_objs = get_objects_with_difference(
                    self.dummy_ground_truth_objects, diff_trans.diff_ground_truth, 0.0
                )
                ap, aph = self._evaluate_ap_aph_for_label(
                    est_objs, gt_objs, AutowareLabel.CAR, MatchingMode.CENTERDISTANCE, 0.5
                )
                out_ap: AnswerAP = AnswerAP.from_ap(ap)
                out_aph: AnswerAP = AnswerAP.from_ap(aph)

                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(out_aph, ans_aph, f"out_aph = {str(out_aph)}, ans_aph = {str(ans_aph)}")

    def test_ap_center_distance_yaw_difference(self):
        """[summary]
        Test AP and APH with center distance matching for yaw difference.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Given diff_yaw, check if ap and aph are almost correct.
        """
        patterns = self._get_common_yaw_patterns()

        for n, (diff_yaw, ans_ap, ans_aph) in enumerate(patterns):
            with self.subTest(f"Test AP and APH with center distance matching for yaw difference: {n + 1}"):
                est_objs = get_objects_with_difference(
                    self.dummy_estimated_objects, (0.0, 0.0, 0.0), diff_yaw.diff_estimated
                )
                gt_objs = get_objects_with_difference(
                    self.dummy_ground_truth_objects, (0.0, 0.0, 0.0), diff_yaw.diff_ground_truth
                )
                ap, aph = self._evaluate_ap_aph_for_label(
                    est_objs, gt_objs, AutowareLabel.CAR, MatchingMode.CENTERDISTANCE, 0.5
                )
                out_ap: AnswerAP = AnswerAP.from_ap(ap)
                out_aph: AnswerAP = AnswerAP.from_ap(aph)

                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(out_aph, ans_aph, f"out_aph = {str(out_aph)}, ans_aph = {str(ans_aph)}")

    def test_ap_center_distance_random_objects(self):
        """[summary]
        Test AP and APH with center distance matching for random objects.

        test objects:
            dummy_estimated_objects (List[DynamicObject])
            dummy_ground_truth_objects (List[DynamicObject])

        test target_labels:
            MOTORBIKE

        test patterns:
            Check if ap and aph are almost correct.
        """
        # ap and aph is nan since no MOTORBIKE in the estimated_objects
        ans_ap = 0.0
        ans_aph = 0.0

        ap, aph = self._evaluate_ap_aph_for_label(
            self.dummy_estimated_objects,
            self.dummy_ground_truth_objects,
            AutowareLabel.MOTORBIKE,
            MatchingMode.CENTERDISTANCE,
            0.5,
        )

        self.assertEqual(ap.ap, ans_ap)
        self.assertEqual(aph.ap, ans_aph)

    # Test BEV center distance
    def test_ap_center_distance_bev_translation_difference(self):
        """[summary]
        Test AP and APH with center distance matching for translation difference.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Given diff_distance, check if ap and aph are almost correct.
        """
        patterns = self._get_common_translation_patterns()

        for n, (diff_trans, ans_ap, ans_aph) in enumerate(patterns):
            with self.subTest(f"Test AP and APH with center distance matching for translation difference: {n + 1}"):
                est_objs = get_objects_with_difference(self.dummy_estimated_objects, diff_trans.diff_estimated, 0.0)
                gt_objs = get_objects_with_difference(
                    self.dummy_ground_truth_objects, diff_trans.diff_ground_truth, 0.0
                )
                ap, aph = self._evaluate_ap_aph_for_label(
                    est_objs, gt_objs, AutowareLabel.CAR, MatchingMode.CENTERDISTANCEBEV, 0.5
                )
                out_ap: AnswerAP = AnswerAP.from_ap(ap)
                out_aph: AnswerAP = AnswerAP.from_ap(aph)

                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(out_aph, ans_aph, f"out_aph = {str(out_aph)}, ans_aph = {str(ans_aph)}")

    def test_ap_center_distance_bev_yaw_difference(self):
        """[summary]
        Test AP and APH with center distance matching for yaw difference.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Given diff_yaw, check if ap and aph are almost correct.
        """
        patterns = self._get_common_yaw_patterns()

        for n, (diff_yaw, ans_ap, ans_aph) in enumerate(patterns):
            with self.subTest(f"Test AP and APH with center distance matching for yaw difference: {n + 1}"):
                est_objs = get_objects_with_difference(
                    self.dummy_estimated_objects, (0.0, 0.0, 0.0), diff_yaw.diff_estimated
                )
                gt_objs = get_objects_with_difference(
                    self.dummy_ground_truth_objects, (0.0, 0.0, 0.0), diff_yaw.diff_ground_truth
                )
                ap, aph = self._evaluate_ap_aph_for_label(
                    est_objs, gt_objs, AutowareLabel.CAR, MatchingMode.CENTERDISTANCEBEV, 0.5
                )
                out_ap: AnswerAP = AnswerAP.from_ap(ap)
                out_aph: AnswerAP = AnswerAP.from_ap(aph)

                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(out_aph, ans_aph, f"out_aph = {str(out_aph)}, ans_aph = {str(ans_aph)}")

    def test_ap_center_distance_bev_random_objects(self):
        """[summary]
        Test AP and APH with center distance matching for random objects.

        test objects:
            dummy_estimated_objects (List[DynamicObject])
            dummy_ground_truth_objects (List[DynamicObject])

        test target_labels:
            MOTORBIKE

        test patterns:
            Check if ap and aph are almost correct.
        """
        # ap and aph is nan since no MOTORBIKE in the estimated_objects
        ans_ap = 0.0
        ans_aph = 0.0

        ap, aph = self._evaluate_ap_aph_for_label(
            self.dummy_estimated_objects,
            self.dummy_ground_truth_objects,
            AutowareLabel.MOTORBIKE,
            MatchingMode.CENTERDISTANCEBEV,
            0.5,
        )

        self.assertEqual(ap.ap, ans_ap)
        self.assertEqual(aph.ap, ans_aph)

    # Test IoU 2D
    def test_ap_iou_2d_translation_difference(self):
        """[summary]
        Test AP and APH with iou 2d matching for translation difference.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Given diff_distance, check if ap and aph are almost correct.
        """
        patterns = self._get_common_translation_patterns()

        for n, (diff_trans, ans_ap, ans_aph) in enumerate(patterns):
            with self.subTest(f"Test AP and APH with iou 2d matching for translation difference: {n + 1}"):
                est_objs = get_objects_with_difference(self.dummy_estimated_objects, diff_trans.diff_estimated, 0.0)
                gt_objs = get_objects_with_difference(
                    self.dummy_ground_truth_objects, diff_trans.diff_ground_truth, 0.0
                )

                ap, aph = self._evaluate_ap_aph_for_label(est_objs, gt_objs, AutowareLabel.CAR, MatchingMode.IOU2D, 0.4)

                out_ap: AnswerAP = AnswerAP.from_ap(ap)
                out_aph: AnswerAP = AnswerAP.from_ap(aph)

                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(out_aph, ans_aph, f"out_aph = {str(out_aph)}, ans_aph = {str(ans_aph)}")

    def test_ap_iou_2d_yaw_difference(self):
        """[summary]
        Test AP and APH with iou 2d matching for yaw difference.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Given diff_yaw, check if ap and aph are almost correct.
        """
        patterns = self._get_common_yaw_patterns()

        for n, (diff_yaw, ans_ap, ans_aph) in enumerate(patterns):
            with self.subTest(f"Test AP and APH with iou 2d matching for yaw difference: {n + 1}"):
                est_objs = get_objects_with_difference(
                    self.dummy_estimated_objects, (0.0, 0.0, 0.0), diff_yaw.diff_estimated
                )
                gt_objs = get_objects_with_difference(
                    self.dummy_ground_truth_objects, (0.0, 0.0, 0.0), diff_yaw.diff_ground_truth
                )

                ap, aph = self._evaluate_ap_aph_for_label(est_objs, gt_objs, AutowareLabel.CAR, MatchingMode.IOU2D, 0.4)

                out_ap: AnswerAP = AnswerAP.from_ap(ap)
                out_aph: AnswerAP = AnswerAP.from_ap(aph)
                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(out_aph, ans_aph, f"out_aph = {str(out_aph)}, ans_aph = {str(ans_aph)}")

    def test_ap_iou_2d_random_objects(self):
        """[summary]
        Test AP and APH with iou 2d matching for random objects.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Check if ap and aph are almost correct.
        """
        # iou_bev is 0.4444444444444444
        # which is over the threshold (0.4)
        ans_ap = 0.9938271604938275
        ans_aph = 0.9938271604938275
        ap, aph = self._evaluate_ap_aph_for_label(
            self.dummy_estimated_objects,
            self.dummy_ground_truth_objects,
            AutowareLabel.CAR,
            MatchingMode.IOU2D,
            0.4,
        )

        self.assertEqual(ap.ap, ans_ap)
        self.assertEqual(aph.ap, ans_aph)

    # Test IoU 3D
    def test_ap_iou_3d_translation_difference(self):
        """[summary]
        Test AP and APH with iou 3d matching for translation difference.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Given diff_distance, check if ap and aph are almost correct.
        """
        patterns = self._get_common_translation_patterns()

        for n, (diff_trans, ans_ap, ans_aph) in enumerate(patterns):
            with self.subTest(f"Test AP and APH with iou 3d matching for translation difference: {n + 1}"):
                est_objs = get_objects_with_difference(self.dummy_estimated_objects, diff_trans.diff_estimated, 0.0)
                gt_objs = get_objects_with_difference(
                    self.dummy_ground_truth_objects, diff_trans.diff_ground_truth, 0.0
                )

                ap, aph = self._evaluate_ap_aph_for_label(est_objs, gt_objs, AutowareLabel.CAR, MatchingMode.IOU3D, 0.2)

                out_ap: AnswerAP = AnswerAP.from_ap(ap)
                out_aph: AnswerAP = AnswerAP.from_ap(aph)

                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(out_aph, ans_aph, f"out_aph = {str(out_aph)}, ans_aph = {str(ans_aph)}")

    def test_ap_iou_3d_yaw_difference(self):
        """[summary]
        Test AP and APH with iou 3d matching for yaw difference.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Given diff_yaw, check if ap and aph are almost correct.
        """
        patterns = self._get_common_yaw_patterns()

        for n, (diff_yaw, ans_ap, ans_aph) in enumerate(patterns):
            with self.subTest(f"Test AP and APH with iou 2d matching for yaw difference: {n + 1}"):
                est_objs = get_objects_with_difference(
                    self.dummy_estimated_objects, (0.0, 0.0, 0.0), diff_yaw.diff_estimated
                )
                gt_objs = get_objects_with_difference(
                    self.dummy_ground_truth_objects, (0.0, 0.0, 0.0), diff_yaw.diff_ground_truth
                )

                ap, aph = self._evaluate_ap_aph_for_label(est_objs, gt_objs, AutowareLabel.CAR, MatchingMode.IOU3D, 0.2)

                out_ap: AnswerAP = AnswerAP.from_ap(ap)
                out_aph: AnswerAP = AnswerAP.from_ap(aph)

                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(out_aph, ans_aph, f"out_aph = {str(out_aph)}, ans_aph = {str(ans_aph)}")

    def test_ap_iou_3d_random_objects(self):
        """[summary]
        Test AP and APH with iou 2d matching for random objects.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Check if ap and aph are almost correct.
        """
        ans_ap = 0.0
        ans_aph = 0.0
        ap, aph = self._evaluate_ap_aph_for_label(
            self.dummy_estimated_objects,
            self.dummy_ground_truth_objects,
            AutowareLabel.CAR,
            MatchingMode.IOU3D,
            0.4,
        )

        self.assertEqual(ap.ap, ans_ap)
        self.assertEqual(aph.ap, ans_aph)

    # Test plane distance
    def test_ap_plane_distance_translation_difference(self):
        """[summary]
        Test AP and APH with plane distance matching for translation difference.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Given diff_distance, check if ap and aph are almost correct.
        """
        patterns = self._get_common_translation_patterns()

        for n, (diff_trans, ans_ap, ans_aph) in enumerate(patterns):
            with self.subTest(f"Test AP and APH with center distance matching for translation difference: {n + 1}"):
                est_objs = get_objects_with_difference(self.dummy_estimated_objects, diff_trans.diff_estimated, 0.0)
                gt_objs = get_objects_with_difference(
                    self.dummy_ground_truth_objects, diff_trans.diff_ground_truth, 0.0
                )
                ap, aph = self._evaluate_ap_aph_for_label(
                    est_objs, gt_objs, AutowareLabel.CAR, MatchingMode.PLANEDISTANCE, 1.0
                )
                out_ap: AnswerAP = AnswerAP.from_ap(ap)
                out_aph: AnswerAP = AnswerAP.from_ap(aph)

                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(out_aph, ans_aph, f"out_aph = {str(out_aph)}, ans_aph = {str(ans_aph)}")

    def test_ap_plane_distance_yaw_difference(self):
        """[summary]
        Test AP and APH with plane distance matching for yaw difference.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Given diff_yaw, check if ap and aph are almost correct.
        """
        # Note that due to the nature of the plane distance, we couldn't use the common yaw patterns.
        # Explanation:
        #
        # In most matching modes (such as IoU or center distance), a large yaw (heading) difference between
        # the estimated and ground truth objects will typically cause the objects to fail matching,
        # resulting in false positives (FP) and thus AP/APH scores of zero.
        #
        # However, for plane distance matching, the matching criterion is based solely on the distance
        # between the projected centers of the objects on a reference plane (usually the ground plane).
        # The yaw (heading) angle of the objects is NOT considered in the matching process.
        #
        # This means:
        # - As long as the centers of the estimated and ground truth objects are within the specified threshold,
        #   they will be considered a match, regardless of how different their orientations (yaw) are.
        # - Therefore, the AP (Average Precision) for plane distance matching will always reflect a successful match
        #   if the centers are close enough, even if the yaw difference is large.
        # - However, APH (Average Precision with Heading) will still penalize large yaw differences, because APH
        #   incorporates the heading similarity into the TP value (using 1 - diff_heading / pi).
        #
        # As a result:
        # - For plane distance matching, the AP result is always the same as the "full TP" case as long as the centers match,
        #   but the APH result will vary according to the yaw difference.
        # - This is different from IoU or center distance matching, where large yaw differences can cause the match to fail
        #   entirely (resulting in FP and AP=0).
        #
        # Therefore, we cannot simply reuse the common yaw patterns (which assume matching will fail for large yaw differences)
        # for plane distance matching. Instead, we must explicitly specify the expected AP and APH for each yaw difference case,
        # as done in the patterns list below.
        patterns: List[Tuple[DiffYaw, AnswerAP, AnswerAP]] = [
            # Given no diff_yaw, ap and aph is 1.0.
            (
                DiffYaw(0.0, 0.0),
                self.answer_tp_full,
                self.answer_tp_full,
            ),
            # Given vertical diff_yaw
            (
                DiffYaw(math.pi / 2.0, 0.0),
                self.answer_tp_full,
                self.answer_aph_yaw_pi_2,
            ),
            # Given vertical diff_yaw
            (
                DiffYaw(-math.pi / 2.0, 0.0),
                self.answer_tp_full,
                self.answer_aph_yaw_pi_2,
            ),
            # Given opposite direction, aph is 0.0.
            (
                DiffYaw(math.pi, 0.0),
                self.answer_tp_full,
                self.answer_aph_yaw_pi,
            ),
            (
                DiffYaw(-math.pi, 0.0),
                self.answer_tp_full,
                self.answer_aph_yaw_pi,
            ),
            # Given diff_yaw is pi/4
            (
                DiffYaw(math.pi / 4.0, 0.0),
                self.answer_tp_full,
                self.answer_aph_yaw_pi_4,
            ),
            (
                DiffYaw(-math.pi / 4.0, 0.0),
                self.answer_tp_full,
                self.answer_aph_yaw_pi_4,
            ),
            # Given diff_yaw is 3*pi/4
            (
                DiffYaw(3 * math.pi / 4.0, 0.0),
                self.answer_tp_full,
                self.answer_partial_yaw_3_pi_4,
            ),
            (
                DiffYaw(-3 * math.pi / 4.0, 0.0),
                self.answer_tp_full,
                self.answer_partial_yaw_3_pi_4,
            ),
        ]

        for n, (diff_yaw, ans_ap, ans_aph) in enumerate(patterns):
            with self.subTest(f"Test AP and APH with plane distance matching for yaw difference: {n + 1}"):
                est_objs = get_objects_with_difference(
                    self.dummy_estimated_objects, (0.0, 0.0, 0.0), diff_yaw.diff_estimated
                )
                gt_objs = get_objects_with_difference(
                    self.dummy_ground_truth_objects, (0.0, 0.0, 0.0), diff_yaw.diff_ground_truth
                )
                ap, aph = self._evaluate_ap_aph_for_label(
                    est_objs, gt_objs, AutowareLabel.CAR, MatchingMode.PLANEDISTANCE, 1
                )
                out_ap: AnswerAP = AnswerAP.from_ap(ap)
                out_aph: AnswerAP = AnswerAP.from_ap(aph)

                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(out_aph, ans_aph, f"out_aph = {str(out_aph)}, ans_aph = {str(ans_aph)}")

    def test_ap_plane_distance_random_objects(self):
        """[summary]
        Test AP and APH with plane distance matching for random objects.

        test objects:
            dummy_ground_truth_objects (List[DynamicObject])
            dummy_ground_truth_objects with diff_distance (List[DynamicObject])

        test patterns:
            Check if ap and aph are almost correct.
        """
        # dummy_estimated_objects[0] (CAR) and dummy_ground_truth_objects[0] (CAR):
        #   pr_corner_points(left, right) = [(0.25, 0.25, 1.0), (0.25, 1.75, 1.0)]
        #   gt_corner_points(left, right) = [(0.5, 0.5, 1.0), (0.5, 1.5, 1.0)]
        #   plane_distance = 0.3535533905932738
        ans_ap_tp = 0.9938271604938275
        ans_ap_tn = 0.0
        ans_aph_tp = 0.9938271604938275
        ans_aph_tn = 0.0

        ap_tp, aph_tp = self._evaluate_ap_aph_for_label(
            self.dummy_estimated_objects,
            self.dummy_ground_truth_objects,
            AutowareLabel.CAR,
            MatchingMode.PLANEDISTANCE,
            1.0,
        )

        ap_tn, aph_tn = self._evaluate_ap_aph_for_label(
            self.dummy_estimated_objects,
            self.dummy_ground_truth_objects,
            AutowareLabel.CAR,
            MatchingMode.PLANEDISTANCE,
            0.2,
        )

        self.assertEqual(ap_tp.ap, ans_ap_tp)
        self.assertEqual(aph_tp.ap, ans_aph_tp)
        self.assertEqual(ap_tn.ap, ans_ap_tn)
        self.assertEqual(aph_tn.ap, ans_aph_tn)

    def test_ap_empty_gt_empty_prediction(self):
        """Test AP and APH when both ground truth and prediction are empty for a label."""
        # Create empty lists for both estimated and ground truth objects
        empty_estimated_objects = []
        empty_ground_truth_objects = []

        ap, aph = self._evaluate_ap_aph_for_label(
            empty_estimated_objects,
            empty_ground_truth_objects,
            AutowareLabel.CAR,
            MatchingMode.CENTERDISTANCE,
            0.5,
        )

        # When both ground truth and prediction are empty, AP should be NaN
        self.assertTrue(np.isnan(ap.ap))
        self.assertTrue(np.isnan(aph.ap))


class TestApTiedConfidence(unittest.TestCase):
    """AP and APH of object results that share a confidence."""

    def setUp(self):
        _, dummy_ground_truth_objects = make_dummy_data()
        self.ground_truth_object: DynamicObject = dummy_ground_truth_objects[0]

    def _make_object_result(
        self,
        confidence: float,
        is_tp: bool,
        diff_yaw: float = 0.0,
    ) -> DynamicObjectWithPerceptionResult:
        """Return a TP (matched with the ground truth) or an FP (no ground truth) with the confidence."""
        estimated_object: DynamicObject = get_objects_with_difference(
            [self.ground_truth_object], (0.0, 0.0, 0.0), diff_yaw
        )[0]
        estimated_object.semantic_score = confidence
        return DynamicObjectWithPerceptionResult(estimated_object, self.ground_truth_object if is_tp else None)

    def _make_tied_object_results(self) -> List[DynamicObjectWithPerceptionResult]:
        """6 results share the top confidence (3 TP with different headings, 3 FP), a TP and an FP rank lower."""
        return [
            self._make_object_result(0.999, is_tp=True),
            self._make_object_result(0.999, is_tp=True, diff_yaw=0.1),
            self._make_object_result(0.999, is_tp=True, diff_yaw=0.7),
            self._make_object_result(0.999, is_tp=False),
            self._make_object_result(0.999, is_tp=False),
            self._make_object_result(0.999, is_tp=False),
            self._make_object_result(0.5, is_tp=True),
            self._make_object_result(0.4, is_tp=False),
        ]

    @staticmethod
    def _evaluate_ap_aph(
        object_results: List[DynamicObjectWithPerceptionResult],
        num_ground_truth: int,
    ) -> Tuple[Ap, Ap]:
        ap, aph = (
            Ap(
                tp_metrics=tp_metrics,
                object_results=object_results,
                num_ground_truth=num_ground_truth,
                target_label=AutowareLabel.CAR,
                matching_mode=MatchingMode.CENTERDISTANCE,
                matching_threshold=1.0,
            )
            for tp_metrics in (TPMetricsAp(), TPMetricsAph())
        )
        return ap, aph

    def test_ap_does_not_depend_on_order_of_tied_confidences(self):
        """AP and APH of the same object results must not change with their order in the list."""
        object_results = self._make_tied_object_results()
        ans_ap, ans_aph = self._evaluate_ap_aph(object_results, num_ground_truth=4)

        # FPs first inside the tie, TPs first inside the tie (as listed), and random orders
        orders = [list(range(len(object_results)))[::-1]]
        orders += [np.random.default_rng(seed).permutation(len(object_results)).tolist() for seed in range(20)]

        for n, order in enumerate(orders):
            with self.subTest(f"Test AP and APH with tied confidences in another order: {n + 1}"):
                ap, aph = self._evaluate_ap_aph([object_results[i] for i in order], num_ground_truth=4)
                self.assertEqual(ap.ap, ans_ap.ap)
                self.assertEqual(aph.ap, ans_aph.ap)
                self.assertEqual(ap.max_f1_score, ans_ap.max_f1_score)
                self.assertEqual(ap.optimal_conf, ans_ap.optimal_conf)

    def test_ap_takes_tied_confidences_as_one_point(self):
        """Object results with the same confidence make one point of the precision-recall curve."""
        ap, _ = self._evaluate_ap_aph(self._make_tied_object_results(), num_ground_truth=4)

        # confidence 0.999: 3 TP, 3 FP -> 0.5: 4 TP, 3 FP -> 0.4: 4 TP, 4 FP
        ans_ap = AnswerAP(
            ap=0.5229276895943562,
            tp_list=[3.0, 4.0, 4.0],
            fp_list=[3.0, 3.0, 4.0],
            precision_list=[0.5, 4.0 / 7.0, 0.5],
            recall_list=[0.75, 1.0, 1.0],
        )
        out_ap = AnswerAP.from_ap(ap)
        self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
        self.assertEqual(ap.conf_list, [0.999, 0.5, 0.4])

    def test_ap_without_tied_confidences(self):
        """Object results with distinct confidences make one point of the precision-recall curve each."""
        object_results = [
            self._make_object_result(0.9, is_tp=True),
            self._make_object_result(0.8, is_tp=False),
            self._make_object_result(0.7, is_tp=True),
            self._make_object_result(0.6, is_tp=False),
        ]
        ans_ap = AnswerAP(
            ap=0.7880658436213992,
            tp_list=[1.0, 1.0, 2.0, 2.0],
            fp_list=[0.0, 1.0, 1.0, 2.0],
            precision_list=[1.0, 0.5, 2.0 / 3.0, 0.5],
            recall_list=[0.5, 0.5, 1.0, 1.0],
        )
        for n, order in enumerate([[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]]):
            with self.subTest(f"Test AP with distinct confidences: {n + 1}"):
                ap, _ = self._evaluate_ap_aph([object_results[i] for i in order], num_ground_truth=2)
                out_ap = AnswerAP.from_ap(ap)
                self.assertEqual(out_ap, ans_ap, f"out_ap = {str(out_ap)}, ans_ap = {str(ans_ap)}")
                self.assertEqual(ap.conf_list, [0.9, 0.8, 0.7, 0.6])


if __name__ == "__main__":
    unittest.main()
