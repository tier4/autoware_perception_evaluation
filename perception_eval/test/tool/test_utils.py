# Copyright 2026 TIER IV, Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Filtering a frame result by distance or by region (`filter_frame_by_distance`, `filter_frame_by_region`).

A ground truth and the estimation matched to it must be counted in the same range, also when the two lie on
different sides of the edge of the range."""

from __future__ import annotations

from typing import List
from typing import Optional
from typing import Tuple

from perception_eval.common import DynamicObject
from perception_eval.common.dataset import FrameGroundTruth
from perception_eval.common.label import AutowareLabel
from perception_eval.common.label import Label
from perception_eval.common.schema import FrameID
from perception_eval.common.shape import Shape
from perception_eval.common.shape import ShapeType
from perception_eval.config.perception_evaluation_config import PerceptionEvaluationConfig
from perception_eval.evaluation.matching.objects_filter import filter_object_results
from perception_eval.evaluation.result.object_result import DynamicObjectWithPerceptionResult
from perception_eval.evaluation.result.object_result_matching import NuscenesObjectMatcher
from perception_eval.evaluation.result.perception_frame_config import CriticalObjectFilterConfig
from perception_eval.evaluation.result.perception_frame_config import PerceptionPassFailConfig
from perception_eval.evaluation.result.perception_frame_result import PerceptionFrameResult
from perception_eval.tool.utils import filter_frame_by_distance
from perception_eval.tool.utils import filter_frame_by_region
from pyquaternion.quaternion import Quaternion
import pytest

TARGET_LABELS = ["car"]
# Edge between two adjacent ranges
EDGE = 36.7
FAR = 200.0


def _car(x: float, uuid: str) -> DynamicObject:
    return DynamicObject(
        unix_time=100,
        frame_id=FrameID.BASE_LINK,
        position=(x, 0.0, 0.0),
        orientation=Quaternion(axis=[0.0, 0.0, 1.0], angle=0.0),
        shape=Shape(shape_type=ShapeType.BOUNDING_BOX, size=(4.5, 1.9, 1.6)),
        velocity=(0.0, 0.0, 0.0),
        semantic_score=0.9,
        semantic_label=Label(AutowareLabel.CAR, "car", []),
        pointcloud_num=100,
        uuid=uuid,
    )


def _frame(ground_truth_x: List[float], estimation_x: List[float]) -> PerceptionFrameResult:
    """A detection frame evaluated over 0 m to 200 m, pass/fail with a plane distance of 2.0 m."""
    config = PerceptionEvaluationConfig(
        dataset_paths=["dummy"],
        frame_id="base_link",
        result_root_directory="/tmp",
        evaluation_config_dict={
            "evaluation_task": "detection",
            "target_labels": TARGET_LABELS,
            "max_x_position": FAR,
            "max_y_position": FAR,
            "min_point_numbers": [0],
            "center_distance_thresholds": [2.0],
            "plane_distance_thresholds": [2.0],
            "label_prefix": "autoware",
        },
        load_raw_data=False,
    )
    ground_truths = [_car(x, f"gt{i}") for i, x in enumerate(ground_truth_x)]
    estimations = [_car(x, f"est{i}") for i, x in enumerate(estimation_x)]
    matcher = NuscenesObjectMatcher(
        evaluation_task=config.evaluation_task,
        metrics_config=config.metrics_config,
        matching_label_policy=config.label_params["matching_label_policy"],
    )
    frame = PerceptionFrameResult(
        object_results=None,
        nuscene_object_results=matcher.match(estimations, ground_truths),
        frame_ground_truth=FrameGroundTruth(unix_time=100, frame_name="0", objects=ground_truths),
        metrics_config=config.metrics_config,
        critical_object_filter_config=CriticalObjectFilterConfig(
            config, TARGET_LABELS, max_x_position_list=[FAR], max_y_position_list=[FAR]
        ),
        frame_pass_fail_config=PerceptionPassFailConfig(config, TARGET_LABELS, matching_threshold_list=[2.0]),
        unix_time=100,
        target_labels=config.target_labels,
    )
    frame.evaluate_frame()
    return frame


def _counts(frame: PerceptionFrameResult) -> Tuple[int, int, int]:
    """Number of (TP, FP, FN)."""
    result = frame.pass_fail_result
    return len(result.tp_object_results), len(result.fp_object_results), len(result.fn_objects)


def _by_distance(frame: PerceptionFrameResult, lower: float, upper: float) -> PerceptionFrameResult:
    return filter_frame_by_distance(frame, lower, upper)


def _by_region(frame: PerceptionFrameResult, lower: float, upper: float) -> PerceptionFrameResult:
    return filter_frame_by_region(frame, x_position=(lower, upper), y_position=(-FAR, FAR))


FILTERS = pytest.mark.parametrize("filter_frame", [_by_distance, _by_region])


@FILTERS
@pytest.mark.parametrize(
    ("ground_truth_x", "estimation_x"),
    [
        (36.0, 37.0),  # the estimation is beyond the edge
        (37.0, 36.0),  # the estimation is short of the edge
    ],
)
def test_matched_pair_across_the_edge_is_counted_with_its_ground_truth(
    filter_frame, ground_truth_x: float, estimation_x: float
) -> None:
    frame = _frame([ground_truth_x], [estimation_x])
    assert _counts(frame) == (1, 0, 0)

    near = _counts(filter_frame(frame, 0.0, EDGE))
    far = _counts(filter_frame(frame, EDGE, FAR))

    # TP in the range of the ground truth, counted nowhere else
    if ground_truth_x < EDGE:
        assert near == (1, 0, 0)
        assert far == (0, 0, 0)
    else:
        assert near == (0, 0, 0)
        assert far == (1, 0, 0)


@FILTERS
def test_pair_inside_one_range_is_unchanged(filter_frame) -> None:
    frame = _frame([30.0, 50.0], [30.5, 50.5])
    assert _counts(frame) == (2, 0, 0)
    assert _counts(filter_frame(frame, 0.0, EDGE)) == (1, 0, 0)
    assert _counts(filter_frame(frame, EDGE, FAR)) == (1, 0, 0)


@FILTERS
def test_unmatched_objects_are_counted_by_their_own_position(filter_frame) -> None:
    # ground truth without estimation at 36 m, estimation without ground truth at 45 m
    frame = _frame([36.0], [45.0])
    assert _counts(frame) == (0, 1, 1)
    assert _counts(filter_frame(frame, 0.0, EDGE)) == (0, 0, 1)
    assert _counts(filter_frame(frame, EDGE, FAR)) == (0, 1, 0)


@pytest.mark.parametrize(
    ("use_ground_truth_position", "ground_truth_x", "is_kept"),
    [
        # default: both of the estimation and the ground truth must be inside the range
        (False, 36.0, False),
        (False, None, False),
        # a matched pair is located by its ground truth, an estimation alone by itself
        (True, 36.0, True),
        (True, 38.0, False),
        (True, None, False),
    ],
)
def test_filter_object_results_use_ground_truth_position(
    use_ground_truth_position: bool, ground_truth_x: Optional[float], is_kept: bool
) -> None:
    """The estimation is at 37.0 m, outside of the range [0 m, 36.7 m]."""
    object_result = DynamicObjectWithPerceptionResult(
        estimated_object=_car(37.0, "est"),
        ground_truth_object=None if ground_truth_x is None else _car(ground_truth_x, "gt"),
    )
    filtered = filter_object_results(
        [object_result],
        target_labels=[AutowareLabel.CAR],
        max_distance_list=[EDGE],
        min_distance_list=[0.0],
        use_ground_truth_position=use_ground_truth_position,
    )
    assert len(filtered) == (1 if is_kept else 0)
