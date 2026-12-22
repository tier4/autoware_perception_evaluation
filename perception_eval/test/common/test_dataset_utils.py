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

from unittest.mock import MagicMock

# NOTE: `dataset` must be imported before `dataset_utils` to avoid a circular import.
from perception_eval.common.dataset import FrameGroundTruth  # noqa: F401
from perception_eval.common.dataset_utils import _get_transforms
from perception_eval.common.dataset_utils import _load_raw_data
from perception_eval.common.schema import FrameID


def _make_nusc(channels):
    """Make a mock of NuScenes which has a calibrated sensor for each channel."""
    pose = {"translation": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]}
    tables = {
        "sample_data": {"sample_data": {"ego_pose_token": "ego_pose"}},
        "ego_pose": {"ego_pose": pose},
        "sensor": {channel: {"channel": channel} for channel in channels},
    }
    nusc = MagicMock()
    nusc.calibrated_sensor = [{**pose, "sensor_token": channel} for channel in channels]
    nusc.get.side_effect = lambda table, token: tables[table][token]
    return nusc


def test_get_transforms_skips_unsupported_channel():
    nusc = _make_nusc(["LIDAR_CONCAT", "LIDAR_REAR_UPPER"])

    matrices = _get_transforms(nusc, "sample_data")

    assert [(m.src, m.dst) for m in matrices] == [
        (FrameID.BASE_LINK, FrameID.MAP),
        (FrameID.LIDAR_CONCAT, FrameID.BASE_LINK),
        (FrameID.LIDAR_CONCAT, FrameID.MAP),
    ]


def test_load_raw_data_skips_unsupported_channel():
    nusc = MagicMock()
    nusc.get.return_value = {"data": {"LIDAR_REAR_UPPER": "token"}}

    assert _load_raw_data(nusc, "sample") == {}
    nusc.get_sample_data_path.assert_not_called()
