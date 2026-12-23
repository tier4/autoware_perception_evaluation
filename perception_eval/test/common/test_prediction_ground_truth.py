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

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any
from typing import Dict
from typing import List
from typing import Tuple

from perception_eval.common.dataset import FrameGroundTruth
from perception_eval.common.dataset import load_all_datasets
from perception_eval.common.evaluation_task import EvaluationTask
from perception_eval.common.label import LabelConverter
from perception_eval.common.schema import FrameID
import pytest

SAMPLE_DATA_DIR = Path(__file__).resolve().parents[1] / "sample_data"

NUM_FUTURE_FRAMES: int = 3
FRAME_INTERVAL: int = 1_000_000  # [us], the key frames are annotated at 1 Hz
STEP_PER_FRAME = (1.5, 0.5, 0.0)  # [m], displacement of the object between two key frames


def _read(directory: Path, table: str) -> List[Dict[str, Any]]:
    with (directory / f"{table}.json").open() as f:
        return json.load(f)


def _write(directory: Path, table: str, records: List[Dict[str, Any]]) -> None:
    with (directory / f"{table}.json").open("w") as f:
        json.dump(records, f)


@pytest.fixture(scope="module")
def ground_truth_frames(tmp_path_factory: pytest.TempPathFactory) -> List[FrameGroundTruth]:
    """Load the sample dataset after extending its single annotated key frame with following key frames.

    The sample dataset holds one key frame with one annotated pedestrian, so no object has a future there.
    The same instance is annotated in `NUM_FUTURE_FRAMES` more key frames, `FRAME_INTERVAL` apart, moving
    `STEP_PER_FRAME` per frame.
    """
    dataset_path = tmp_path_factory.mktemp("prediction_dataset")
    annotation_dir = dataset_path / "annotation"
    shutil.copytree(SAMPLE_DATA_DIR / "annotation", annotation_dir)
    shutil.copytree(SAMPLE_DATA_DIR / "maps", dataset_path / "maps")  # the map table refers to these files

    samples = _read(annotation_dir, "sample")
    annotations = _read(annotation_dir, "sample_annotation")
    sample_data = _read(annotation_dir, "sample_data")
    ego_poses = _read(annotation_dir, "ego_pose")
    assert len(samples) == 1 and len(annotations) == 1

    base_sample, base_annotation = samples[0], annotations[0]
    base_lidar = next(sd for sd in sample_data if sd["channel"] == "LIDAR_TOP")
    base_ego_pose = next(pose for pose in ego_poses if pose["token"] == base_lidar["ego_pose_token"])

    for k in range(1, NUM_FUTURE_FRAMES + 1):
        timestamp = base_sample["timestamp"] + k * FRAME_INTERVAL
        samples.append({**base_sample, "token": f"sample_{k}", "timestamp": timestamp})
        annotations.append(
            {
                **base_annotation,
                "token": f"annotation_{k}",
                "sample_token": f"sample_{k}",
                "translation": [p + k * step for p, step in zip(base_annotation["translation"], STEP_PER_FRAME)],
            }
        )
        sample_data.append(
            {
                **base_lidar,
                "token": f"lidar_{k}",
                "sample_token": f"sample_{k}",
                "ego_pose_token": f"ego_pose_{k}",
                "timestamp": timestamp,
            }
        )
        ego_poses.append({**base_ego_pose, "token": f"ego_pose_{k}", "timestamp": timestamp})

    lidar_records = [sd for sd in sample_data if sd["channel"] == "LIDAR_TOP"]
    for records in (samples, annotations, lidar_records):
        for i, record in enumerate(records):
            record["prev"] = records[i - 1]["token"] if 0 < i else ""
            record["next"] = records[i + 1]["token"] if i + 1 < len(records) else ""

    _write(annotation_dir, "sample", samples)
    _write(annotation_dir, "sample_annotation", annotations)
    _write(annotation_dir, "sample_data", sample_data)
    _write(annotation_dir, "ego_pose", ego_poses)

    evaluation_task = EvaluationTask.PREDICTION
    return load_all_datasets(
        dataset_paths=[dataset_path.as_posix()],
        evaluation_task=evaluation_task,
        label_converter=LabelConverter(evaluation_task, merge_similar_labels=False, label_prefix="autoware"),
        frame_id=FrameID.MAP,
        path_seconds=10.0,
    )


def test_ground_truth_future_is_relative_to_the_current_frame(ground_truth_frames: List[FrameGroundTruth]) -> None:
    """A future waypoint labelled `dt` is where the object is in the frame at `unix_time + dt`.

    The future of an object starts at the next annotated key frame, so its first waypoint is one frame
    interval ahead of the object, not at relative time 0.
    """
    assert len(ground_truth_frames) == NUM_FUTURE_FRAMES + 1
    first_frame = ground_truth_frames[0]
    first = first_frame.objects[0]

    def position_at(unix_time: int) -> Tuple[float, ...]:
        """Annotated position of the object in the key frame at `unix_time`, in the map frame."""
        num_frame, remainder = divmod(unix_time - first_frame.unix_time, FRAME_INTERVAL)
        assert remainder == 0 and 0 <= num_frame <= NUM_FUTURE_FRAMES, "not the time of a key frame"
        return tuple(p + num_frame * step for p, step in zip(first.state.position, STEP_PER_FRAME))

    num_checked = 0
    for frame in ground_truth_frames:
        for ground_truth in frame.objects:
            assert ground_truth.state.position == pytest.approx(position_at(frame.unix_time))
            assert len(ground_truth.predicted_paths) == 1
            path = ground_truth.predicted_paths[0]
            assert len(path.relative_timestamps) == len(path.states)
            for relative_timestamp, state in zip(path.relative_timestamps, path.states):
                assert state.position == pytest.approx(position_at(frame.unix_time + relative_timestamp))
                num_checked += 1
    # 3 + 2 + 1 waypoints; the object of the last frame has no future and is not loaded
    assert num_checked == sum(range(1, NUM_FUTURE_FRAMES + 1))

    assert first.predicted_paths[0].relative_timestamps == [k * FRAME_INTERVAL for k in range(1, NUM_FUTURE_FRAMES + 1)]
    assert first.relative_timestamps == [first.predicted_paths[0].relative_timestamps]
