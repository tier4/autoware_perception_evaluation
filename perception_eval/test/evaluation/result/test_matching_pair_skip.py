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

"""Skipping the matching score of pairs that cannot match (NuscenesObjectMatcher._compute_matching_matrix).

The skipped pairs are chosen with a lower bound of their matching value; the matching result must be identical to
computing every pair, and the bound must never exceed the real value."""

from __future__ import annotations

import math
from typing import List
from typing import Tuple

import numpy as np
from perception_eval.common import DynamicObject
from perception_eval.common.evaluation_task import EvaluationTask
from perception_eval.common.label import AutowareLabel
from perception_eval.common.label import Label
from perception_eval.common.schema import FrameID
from perception_eval.common.shape import Shape
from perception_eval.common.shape import ShapeType
from perception_eval.evaluation.matching import CenterDistanceBEVMatching
from perception_eval.evaluation.matching import CenterDistanceMatching
from perception_eval.evaluation.matching import MatchingLabelPolicy
from perception_eval.evaluation.matching import PlaneDistanceMatching
from perception_eval.evaluation.metrics.metrics_score_config import MetricsScoreConfig
import perception_eval.evaluation.result.object_result_matching as matching_module
from perception_eval.evaluation.result.object_result_matching import NuscenesObjectMatcher
from pyquaternion.quaternion import Quaternion
import pytest
from shapely.geometry import Polygon

LABELS = {
    AutowareLabel.CAR: ((4.5, 1.9, 1.6), "car"),
    AutowareLabel.PEDESTRIAN: ((0.6, 0.6, 1.7), "pedestrian"),
    AutowareLabel.BICYCLE: ((1.8, 0.7, 1.5), "bicycle"),
}


def _object(rng: np.random.Generator, label: AutowareLabel, xy: Tuple[float, float], polygon: bool) -> DynamicObject:
    size, name = LABELS[label]
    yaw = float(rng.uniform(-math.pi, math.pi))
    if polygon:
        # an irregular cluster footprint around the center (object frame)
        angles = np.sort(rng.uniform(0, 2 * math.pi, 6))
        radii = rng.uniform(0.3, 2.5, 6)
        shape = Shape(
            shape_type=ShapeType.POLYGON,
            size=size,
            footprint=Polygon([(r * math.cos(a), r * math.sin(a), 0.0) for r, a in zip(radii, angles)]),
        )
    else:
        shape = Shape(shape_type=ShapeType.BOUNDING_BOX, size=size)
    return DynamicObject(
        unix_time=100,
        frame_id=FrameID.BASE_LINK,
        position=(xy[0], xy[1], float(rng.uniform(-0.5, 0.5))),
        orientation=Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw),
        shape=shape,
        semantic_score=float(rng.uniform(0.1, 1.0)),
        semantic_label=Label(label, name, []),
        velocity=(0.0, 0.0, 0.0),
        uuid=f"{name}-{rng.integers(1 << 30)}",
    )


def _dense_scene(seed: int) -> Tuple[List[DynamicObject], List[DynamicObject]]:
    """A dense scene: ground truths over 100 m x 100 m, estimates near some of them (within the thresholds and
    just beyond), plus unrelated estimates and cluster polygons."""
    rng = np.random.default_rng(seed)
    labels = list(LABELS)
    ground_truths = [
        _object(rng, labels[i % 3], (rng.uniform(-50, 50), rng.uniform(-50, 50)), polygon=False) for i in range(80)
    ]
    estimates = []
    for gt in ground_truths[:60]:
        offset = rng.uniform(0.0, 5.0) * np.array([math.cos(t := rng.uniform(0, 2 * math.pi)), math.sin(t)])
        label = gt.semantic_label.label if rng.uniform() < 0.8 else labels[int(rng.integers(3))]
        estimates.append(_object(rng, label, tuple(np.asarray(gt.state.position[:2]) + offset), polygon=False))
    for i in range(30):
        estimates.append(_object(rng, labels[i % 3], (rng.uniform(-50, 50), rng.uniform(-50, 50)), polygon=i % 3 == 0))
    return estimates, ground_truths


def _metrics_config() -> MetricsScoreConfig:
    return MetricsScoreConfig(
        evaluation_task=EvaluationTask.DETECTION,
        target_labels=list(LABELS),
        center_distance_thresholds=[0.5, 2.0, 4.0],
        center_distance_bev_thresholds=[0.5, 2.0, 4.0],
        plane_distance_thresholds=[0.5, 2.0, 4.0],
    )


def _pairs(results) -> dict:
    """(mode, label, threshold) -> list of (estimated uuid, ground truth uuid or None) in result order."""
    return {
        (mode, label, threshold): [
            (r.estimated_object.uuid, r.ground_truth_object.uuid if r.ground_truth_object is not None else None)
            for r in object_results
        ]
        for mode, by_label in results.items()
        for label, by_threshold in by_label.items()
        for threshold, object_results in by_threshold.items()
    }


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    "policy", [MatchingLabelPolicy.DEFAULT, MatchingLabelPolicy.ALLOW_ANY, MatchingLabelPolicy.ALLOW_UNKNOWN]
)
def test_skipping_unmatchable_pairs_keeps_the_matching_result(monkeypatch, seed, policy) -> None:
    estimates, ground_truths = _dense_scene(seed)
    matcher = NuscenesObjectMatcher(
        evaluation_task=EvaluationTask.DETECTION,
        metrics_config=_metrics_config(),
        matching_label_policy=policy,
        matching_class_agnostic_fps=policy == MatchingLabelPolicy.DEFAULT,
    )

    skipped = {"pairs": 0, "skipped": 0}
    bound = matching_module._distance_lower_bound

    def counting_bound(est, gt, module, max_threshold):
        result = bound(est, gt, module, max_threshold)
        if result is not None:
            skipped["pairs"] += result.size
            skipped["skipped"] += int(np.count_nonzero(result > max_threshold))
        return result

    monkeypatch.setattr(matching_module, "_distance_lower_bound", counting_bound)
    with_skip = _pairs(matcher.match(estimates, ground_truths))
    monkeypatch.setattr(matching_module, "_distance_lower_bound", lambda *args: None)
    without_skip = _pairs(matcher.match(estimates, ground_truths))

    assert with_skip == without_skip
    assert sum(len(v) for v in with_skip.values()) > 0
    # the scene is dense enough that most pairs are skipped
    assert skipped["skipped"] > 0.8 * skipped["pairs"]


@pytest.mark.parametrize("seed", [0, 1])
def test_lower_bound_never_exceeds_the_matching_value(seed) -> None:
    estimates, ground_truths = _dense_scene(seed)
    for module in (CenterDistanceMatching, CenterDistanceBEVMatching, PlaneDistanceMatching):
        bound = matching_module._distance_lower_bound(estimates, ground_truths, module, max_threshold=4.0)
        assert bound is not None
        for i, est in enumerate(estimates):
            for j, gt in enumerate(ground_truths):
                value = module(est, gt).value
                assert bound[i, j] <= value + 1e-9, (module.__name__, i, j, bound[i, j], value)


def test_placeholder_never_wins() -> None:
    estimates, ground_truths = _dense_scene(0)
    placeholder = matching_module._unmatchable(PlaneDistanceMatching, estimates[0], None)
    assert not placeholder.is_better_than(1e9)
    real = PlaneDistanceMatching(estimates[0], ground_truths[0])
    assert real.is_better_than(placeholder.value)
