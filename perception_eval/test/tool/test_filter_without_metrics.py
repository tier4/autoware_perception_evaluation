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

"""Frame filtering without metrics (`evaluate_metrics=False`) and the vectorized analyzer distance filter.

Skipping the metrics must not change the pass/fail result, the copy must share `metrics_score` with the
source frame, and the source frame must stay unchanged. `PerceptionAnalyzer3D.filter_by_distance` must give
the same rows as the loop over the object pairs it replaced."""

from __future__ import annotations

from copy import deepcopy
import math
import tempfile
from typing import Iterator
from typing import List
from typing import Tuple

import numpy as np
import pandas as pd
from perception_eval.common import DynamicObject
from perception_eval.common.dataset import FrameGroundTruth
from perception_eval.common.label import AutowareLabel
from perception_eval.common.label import Label
from perception_eval.common.schema import FrameID
from perception_eval.common.shape import Shape
from perception_eval.common.shape import ShapeType
from perception_eval.common.transform import HomogeneousMatrix
from perception_eval.config import PerceptionEvaluationConfig
from perception_eval.evaluation.result.perception_frame_config import CriticalObjectFilterConfig
from perception_eval.evaluation.result.perception_frame_config import PerceptionPassFailConfig
from perception_eval.evaluation.result.perception_frame_result import PerceptionFrameResult
from perception_eval.manager import PerceptionEvaluationManager
from perception_eval.tool import PerceptionAnalyzer3D
from perception_eval.tool.utils import filter_frame_by_distance
from perception_eval.tool.utils import filter_frame_by_region
from pyquaternion import Quaternion
import pytest

TARGET_LABELS = ["car", "bicycle", "pedestrian"]
LABELS = {
    "car": (AutowareLabel.CAR, (4.5, 1.9, 1.6)),
    "bicycle": (AutowareLabel.BICYCLE, (1.8, 0.7, 1.5)),
    "pedestrian": (AutowareLabel.PEDESTRIAN, (0.6, 0.6, 1.7)),
}


def _config(root: str) -> PerceptionEvaluationConfig:
    return PerceptionEvaluationConfig(
        dataset_paths=[root],
        frame_id="base_link",
        result_root_directory=root,
        evaluation_config_dict={
            "evaluation_task": "detection",
            "target_labels": TARGET_LABELS,
            "max_x_position": 102.4,
            "max_y_position": 102.4,
            "center_distance_thresholds": [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
            "center_distance_bev_thresholds": [[1.0, 1.0, 1.0]],
            "plane_distance_thresholds": [2.0, 3.0],
            "iou_2d_thresholds": [0.5, 0.5, 0.5],
            "iou_3d_thresholds": [0.5, 0.5, 0.5],
            "min_point_numbers": [0, 0, 0],
            "label_prefix": "autoware",
            "merge_similar_labels": False,
        },
        load_raw_data=False,
    )


def _object(name: str, xy: Tuple[float, float], yaw: float, uuid: str, score: float = 1.0) -> DynamicObject:
    label, size = LABELS[name]
    return DynamicObject(
        unix_time=100,
        frame_id=FrameID.BASE_LINK,
        position=(xy[0], xy[1], 0.5),
        orientation=Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw),
        shape=Shape(shape_type=ShapeType.BOUNDING_BOX, size=size),
        semantic_score=score,
        semantic_label=Label(label, name, []),
        velocity=(1.0, 0.0, 0.0),
        uuid=uuid,
        pointcloud_num=10,
    )


def _scene(rng: np.random.Generator, index: int) -> Tuple[List[DynamicObject], List[DynamicObject]]:
    """Ground truths 0-90 m around ego; estimates near most of them (TP), some missed (FN), some extra (FP)."""
    ground_truths, estimates = [], []
    for k in range(25):
        name = TARGET_LABELS[k % 3]
        distance, angle = rng.uniform(0.0, 90.0), rng.uniform(-math.pi, math.pi)
        xy = (distance * math.cos(angle), distance * math.sin(angle))
        yaw = float(rng.uniform(-math.pi, math.pi))
        ground_truths.append(_object(name, xy, yaw, f"gt-{index}-{k}"))
        if rng.uniform() < 0.8:
            noise = rng.normal(0.0, 0.7, 2)
            estimate_name = name if rng.uniform() < 0.9 else TARGET_LABELS[(k + 1) % 3]
            estimates.append(
                _object(
                    estimate_name,
                    (xy[0] + noise[0], xy[1] + noise[1]),
                    yaw + float(rng.normal(0.0, 0.2)),
                    f"est-{index}-{k}",
                    float(rng.uniform(0.2, 1.0)),
                )
            )
    for k in range(5):
        xy = tuple(rng.uniform(-80.0, 80.0, 2))
        estimates.append(_object(TARGET_LABELS[k % 3], xy, 0.0, f"fp-{index}-{k}", float(rng.uniform(0.2, 1.0))))
    return estimates, ground_truths


@pytest.fixture(scope="module")
def scene() -> Iterator[Tuple[PerceptionEvaluationConfig, List[PerceptionFrameResult]]]:
    with tempfile.TemporaryDirectory() as root:
        config = _config(root)
        manager = PerceptionEvaluationManager(config, load_ground_truth=False)
        critical = CriticalObjectFilterConfig(
            evaluator_config=manager.evaluator_config,
            target_labels=TARGET_LABELS,
            max_x_position_list=[100.0] * 3,
            max_y_position_list=[100.0] * 3,
        )
        pass_fail = PerceptionPassFailConfig(
            evaluator_config=manager.evaluator_config,
            target_labels=TARGET_LABELS,
            matching_threshold_list=[2.0] * 3,
        )
        rng = np.random.default_rng(42)
        frames = []
        for index in range(4):
            ego2map = HomogeneousMatrix(
                (10.0 * index, -3.0, 0.0),
                Quaternion(axis=[0.0, 0.0, 1.0], angle=0.3 * index),
                src=FrameID.BASE_LINK,
                dst=FrameID.MAP,
            )
            estimates, ground_truths = _scene(rng, index)
            frame_gt = FrameGroundTruth(
                unix_time=100 * (index + 1),
                frame_name=str(index),
                objects=ground_truths,
                transforms=[ego2map],
                scene_id="scene",
            )
            frames.append(manager.add_frame_result(100 * (index + 1), frame_gt, estimates, critical, pass_fail))
        yield config, frames


def _pair(result) -> Tuple:
    estimated, ground_truth = result.estimated_object, result.ground_truth_object
    return (
        None if estimated is None else estimated.uuid,
        None if ground_truth is None else ground_truth.uuid,
    )


def _pass_fail(frame: PerceptionFrameResult) -> Tuple:
    result = frame.pass_fail_result
    return (
        [_pair(r) for r in result.tp_object_results],
        [_pair(r) for r in result.fp_object_results],
        [o.uuid for o in result.tn_objects],
        [o.uuid for o in result.fn_objects],
    )


def _nuscene_results(frame: PerceptionFrameResult) -> List:
    return [
        result
        for per_label in frame.nuscene_object_results.values()
        for per_threshold in per_label.values()
        for results in per_threshold.values()
        for result in results
    ]


def _no_metrics(*_args, **_kwargs) -> None:
    raise AssertionError("metrics evaluated with evaluate_metrics=False")


def test_scene_is_not_trivial(scene) -> None:
    _, frames = scene
    tp, fp, _, fn = (sum(len(_pass_fail(f)[i]) for f in frames) for i in range(4))
    assert tp > 20 and fp > 5 and fn > 5


def test_evaluate_frame_without_metrics_same_pass_fail(scene) -> None:
    _, frames = scene
    for frame in frames:
        with_metrics, without_metrics = deepcopy(frame), deepcopy(frame)
        with_metrics.evaluate_frame()
        without_metrics.metrics_score.evaluate_detection = _no_metrics
        without_metrics.evaluate_frame(evaluate_metrics=False)
        assert _pass_fail(without_metrics) == _pass_fail(with_metrics)


@pytest.mark.parametrize("distance", [(0.0, 30.0), (30.0, 60.0), (20.0, 200.0), (95.0, 120.0)])
def test_filter_frame_by_distance_without_metrics(scene, distance: Tuple[float, float]) -> None:
    _, frames = scene
    for frame in frames:
        before = (_pass_fail(frame), str(frame.metrics_score))
        with_metrics = filter_frame_by_distance(frame, *distance)
        without_metrics = filter_frame_by_distance(frame, *distance, evaluate_metrics=False)
        assert _pass_fail(without_metrics) == _pass_fail(with_metrics)
        assert without_metrics.metrics_score is frame.metrics_score  # shared, not re-evaluated
        assert with_metrics.metrics_score is not frame.metrics_score
        assert (_pass_fail(frame), str(frame.metrics_score)) == before  # the source is unchanged


@pytest.mark.parametrize("region", [((-30.0, 30.0), (-10.0, 10.0)), ((0.0, 100.0), (-100.0, 0.0))])
def test_filter_frame_by_region_without_metrics(scene, region) -> None:
    _, frames = scene
    for frame in frames:
        before = (_pass_fail(frame), str(frame.metrics_score))
        with_metrics = filter_frame_by_region(frame, *region)
        without_metrics = filter_frame_by_region(frame, *region, evaluate_metrics=False)
        assert _pass_fail(without_metrics) == _pass_fail(with_metrics)
        assert without_metrics.metrics_score is frame.metrics_score
        assert (_pass_fail(frame), str(frame.metrics_score)) == before


def test_filtered_copies_share_the_object_results(scene) -> None:
    _, frames = scene
    frame = frames[0]
    filtered = filter_frame_by_distance(frame, 0.0, 200.0, evaluate_metrics=False)
    source = {id(r) for r in _nuscene_results(frame)}
    shared = {id(r) for r in _nuscene_results(filtered)}
    assert shared and shared <= source  # the same result objects, not copies
    tp = filtered.pass_fail_result.tp_object_results
    assert tp and {id(r) for r in tp} <= source
    ground_truths = {id(o) for o in frame.frame_ground_truth.objects}
    copied_ground_truths = {id(o) for o in filtered.frame_ground_truth.objects}
    assert copied_ground_truths and copied_ground_truths <= ground_truths
    assert filtered.pass_fail_result is not frame.pass_fail_result
    assert filtered.frame_ground_truth is not frame.frame_ground_truth


# --- PerceptionAnalyzer3D.filter_by_distance --------------------------------------------------------


def _loop_filter_by_distance(df: pd.DataFrame, distance: Tuple[float, float]) -> pd.DataFrame:
    """The implementation before vectorization."""
    mask = np.array(
        [
            [np.logical_and(distance[0] <= group["distance"], group["distance"] < distance[1]).any()] * 2
            for _, group in df.groupby(level=0)
        ]
    ).reshape(-1)
    return df[mask]


def _random_pairs(rng: np.random.Generator, num_pairs: int) -> pd.DataFrame:
    distances = rng.uniform(0.0, 120.0, 2 * num_pairs)
    # whole metres too, so that rows fall exactly on the range bounds
    distances[::3] = np.round(distances[::3] / 10.0) * 10.0
    distances[rng.uniform(size=2 * num_pairs) < 0.3] = np.nan  # FP / FN rows have one side missing
    index = pd.MultiIndex.from_product([range(num_pairs), ["ground_truth", "estimation"]])
    return pd.DataFrame({"distance": distances, "x": rng.normal(size=2 * num_pairs)}, index=index)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("distance", [(0.0, 30.0), (30.0, 60.0), (-1.0, 1000.0)])
def test_filter_by_distance_same_as_loop_on_random_pairs(seed: int, distance: Tuple[float, float]) -> None:
    df = _random_pairs(np.random.default_rng(seed), 300)
    expected = _loop_filter_by_distance(df, distance)
    actual = PerceptionAnalyzer3D.filter_by_distance(None, distance, df=df)
    pd.testing.assert_frame_equal(actual, expected)


def test_filter_by_distance_empty_selection() -> None:
    df = _random_pairs(np.random.default_rng(0), 20)
    actual = PerceptionAnalyzer3D.filter_by_distance(None, (500.0, 600.0), df=df)
    assert actual.empty
    pd.testing.assert_frame_equal(actual, _loop_filter_by_distance(df, (500.0, 600.0)))


@pytest.mark.parametrize("distance", [(0.0, 30.0), (30.0, 60.0), (60.0, 100.0)])
def test_filter_by_distance_same_as_loop_on_analyzer_data(scene, distance: Tuple[float, float]) -> None:
    config, frames = scene
    analyzer = PerceptionAnalyzer3D(config)
    analyzer.add(frames)
    assert len(analyzer.df) > 0
    expected = _loop_filter_by_distance(analyzer.df, distance)
    pd.testing.assert_frame_equal(analyzer.filter_by_distance(distance), expected)
    assert 0 < len(expected) < len(analyzer.df)
