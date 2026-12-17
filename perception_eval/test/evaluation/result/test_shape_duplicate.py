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

"""One pedestrian published twice (bounding box + polygon, different object ids) must count once
when `shape_duplicate_distance` is set, and twice (one TP + one FP) when it is not."""

from __future__ import annotations

from typing import List
from typing import Optional
from typing import Tuple

from perception_eval.common import DynamicObject
from perception_eval.common.evaluation_task import EvaluationTask
from perception_eval.common.label import AutowareLabel
from perception_eval.common.label import Label
from perception_eval.common.schema import FrameID
from perception_eval.common.shape import Shape
from perception_eval.common.shape import ShapeType
from perception_eval.evaluation.matching import MatchingMode
from perception_eval.evaluation.metrics.metrics_score_config import MetricsScoreConfig
from perception_eval.evaluation.result.object_result_matching import get_object_results
from perception_eval.evaluation.result.object_result_matching import NuscenesObjectMatcher
from pyquaternion.quaternion import Quaternion
import pytest
from shapely.geometry import Polygon

NAMES = {AutowareLabel.PEDESTRIAN: "pedestrian", AutowareLabel.CAR: "car"}


def _object(
    uuid: str, label: AutowareLabel, xy: Tuple[float, float], polygon: bool, score: float = 0.9
) -> DynamicObject:
    size = (0.6, 0.6, 1.7)
    if polygon:
        shape = Shape(
            shape_type=ShapeType.POLYGON,
            size=size,
            footprint=Polygon([(-0.3, -0.3, 0.0), (0.3, -0.3, 0.0), (0.3, 0.3, 0.0), (-0.3, 0.3, 0.0)]),
        )
    else:
        shape = Shape(shape_type=ShapeType.BOUNDING_BOX, size=size)
    return DynamicObject(
        unix_time=100,
        frame_id=FrameID.BASE_LINK,
        position=(xy[0], xy[1], 0.0),
        orientation=Quaternion(axis=[0.0, 0.0, 1.0], angle=0.0),
        shape=shape,
        semantic_score=score,
        semantic_label=Label(label, NAMES[label], []),
        velocity=(0.0, 0.0, 0.0),
        uuid=uuid,
    )


def _scene() -> Tuple[List[DynamicObject], List[DynamicObject]]:
    ground_truths = [_object("gt-ped", AutowareLabel.PEDESTRIAN, (10.0, 0.0), polygon=False)]
    estimations = [
        # the same pedestrian, published as a bounding box and as a polygon with different object ids
        _object("ped-bbox", AutowareLabel.PEDESTRIAN, (10.1, 0.0), polygon=False, score=0.9),
        _object("ped-polygon", AutowareLabel.PEDESTRIAN, (10.5, 0.3), polygon=True, score=0.8),
        # a polygon pedestrian far from anything: a real FP, must stay
        _object("ped-far", AutowareLabel.PEDESTRIAN, (30.0, 0.0), polygon=True, score=0.7),
        # a car polygon next to the pedestrian: other label, must stay
        _object("car-polygon", AutowareLabel.CAR, (10.3, 0.2), polygon=True, score=0.6),
    ]
    return estimations, ground_truths


def _fp_uuids(results) -> List[str]:
    return sorted(r.estimated_object.uuid for r in results if r.ground_truth_object is None)


@pytest.mark.parametrize(
    "distance, expected_fps",
    [
        (None, ["car-polygon", "ped-far", "ped-polygon"]),
        (1.0, ["car-polygon", "ped-far"]),
        (0.2, ["car-polygon", "ped-far", "ped-polygon"]),  # the copy is 0.5 m away
    ],
)
def test_get_object_results_shape_duplicate(distance: Optional[float], expected_fps: List[str]) -> None:
    estimations, ground_truths = _scene()
    results = get_object_results(
        evaluation_task=EvaluationTask.DETECTION,
        estimated_objects=estimations,
        ground_truth_objects=ground_truths,
        matchable_thresholds=[2.0, 2.0],
        shape_duplicate_distance=distance,
    )
    matched = [r.estimated_object.uuid for r in results if r.ground_truth_object is not None]
    assert matched == ["ped-bbox"]
    assert _fp_uuids(results) == expected_fps


@pytest.mark.parametrize(
    "distance, expected_fps",
    [(None, ["ped-polygon"]), (1.0, [])],
)
def test_nuscenes_matcher_shape_duplicate(distance: Optional[float], expected_fps: List[str]) -> None:
    estimations, ground_truths = _scene()
    estimations = [e for e in estimations if e.uuid != "ped-far" and e.uuid != "car-polygon"]
    matcher = NuscenesObjectMatcher(
        evaluation_task=EvaluationTask.DETECTION,
        metrics_config=MetricsScoreConfig(
            evaluation_task=EvaluationTask.DETECTION,
            target_labels=[AutowareLabel.PEDESTRIAN],
            center_distance_bev_thresholds=[2.0],
        ),
        shape_duplicate_distance=distance,
    )
    results = matcher.match(estimations, ground_truths)[MatchingMode.CENTERDISTANCEBEV][AutowareLabel.PEDESTRIAN][2.0]
    assert [r.estimated_object.uuid for r in results if r.ground_truth_object is not None] == ["ped-bbox"]
    assert _fp_uuids(results) == expected_fps
