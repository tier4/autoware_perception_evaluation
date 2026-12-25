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

import math
from typing import Tuple

import numpy as np
from perception_eval.common.dataset import (  # noqa: F401  (dataset has to be imported before dataset_utils)
    FrameGroundTruth,
)
from perception_eval.common.dataset_utils import _merge_boxes
from perception_eval.common.label import AutowareLabel
from perception_eval.common.label import LabelConverter
from perception_eval.common.object import DynamicObject
from perception_eval.common.schema import FrameID
from perception_eval.common.shape import Shape
from perception_eval.common.shape import ShapeType
from pyquaternion import Quaternion
import pytest

LABEL_CONVERTER = LabelConverter("detection", merge_similar_labels=False, label_prefix="autoware")

TRAILER_CENTER = (20.0, 5.0)  # [m] x, y
TRACTOR_LENGTH, TRACTOR_WIDTH = 6.0, 2.5  # [m]
TRAILER_LENGTH, TRAILER_WIDTH = 12.0, 2.5  # [m]
OVERLAP = 1.0  # [m] from the coupling to the front end of the trailer and to the rear end of the tractor unit
SPEED = 5.0  # [m/s]


def _make_box(
    name: str,
    position: Tuple[float, float, float],
    yaw: float,
    size: Tuple[float, float, float],
) -> DynamicObject:
    """Make a ground truth box. `size` is (length, width, height) and `position` is the center of the box."""
    length, width, height = size
    return DynamicObject(
        unix_time=0,
        frame_id=FrameID.BASE_LINK,
        position=position,
        orientation=Quaternion(axis=[0, 0, 1], angle=yaw),
        shape=Shape(shape_type=ShapeType.BOUNDING_BOX, size=(width, length, height)),
        velocity=(SPEED * math.cos(yaw), SPEED * math.sin(yaw), 0.0),
        semantic_score=1.0,
        semantic_label=LABEL_CONVERTER.convert_label(name),
        pointcloud_num=100,
        uuid=name,
    )


def _merge_tractor_and_trailer(
    trailer_yaw: float,
    articulation: float = 0.0,
    tractor_z_and_height: Tuple[float, float] = (1.5, 3.0),
    trailer_z_and_height: Tuple[float, float] = (2.0, 4.0),
    tractor_first: bool = True,
) -> DynamicObject:
    """Merge a tractor unit and the semi trailer it pulls.

    The trailer is behind the tractor unit and the two boxes overlap around the coupling. The tractor unit is
    turned by `articulation` around the coupling, as in a turn.
    """
    trailer_x, trailer_y = TRAILER_CENTER
    tractor_yaw = trailer_yaw + articulation
    coupling_x = trailer_x + (TRAILER_LENGTH / 2 - OVERLAP) * math.cos(trailer_yaw)
    coupling_y = trailer_y + (TRAILER_LENGTH / 2 - OVERLAP) * math.sin(trailer_yaw)
    tractor_x = coupling_x + (TRACTOR_LENGTH / 2 - OVERLAP) * math.cos(tractor_yaw)
    tractor_y = coupling_y + (TRACTOR_LENGTH / 2 - OVERLAP) * math.sin(tractor_yaw)

    tractor_z, tractor_height = tractor_z_and_height
    trailer_z, trailer_height = trailer_z_and_height
    tractor = _make_box(
        "tractor_unit", (tractor_x, tractor_y, tractor_z), tractor_yaw, (TRACTOR_LENGTH, TRACTOR_WIDTH, tractor_height)
    )
    trailer = _make_box(
        "semi_trailer", (trailer_x, trailer_y, trailer_z), trailer_yaw, (TRAILER_LENGTH, TRAILER_WIDTH, trailer_height)
    )
    car = _make_box("car", (-10.0, 0.0, 0.8), 0.0, (4.5, 1.8, 1.6))

    boxes = [tractor, trailer, car] if tractor_first else [trailer, tractor, car]
    merged_boxes = _merge_boxes(boxes, LABEL_CONVERTER.merge_info)

    # the other objects are passed as they are
    assert len(merged_boxes) == 2
    assert merged_boxes[0] is car

    merged = merged_boxes[1]
    assert merged.semantic_label.label == AutowareLabel.TRUCK
    return merged


def _yaw_difference(yaw1: float, yaw2: float) -> float:
    """Absolute difference of two yaw angles in [0, pi]."""
    return abs(math.atan2(math.sin(yaw1 - yaw2), math.cos(yaw1 - yaw2)))


def _yaw(box: DynamicObject) -> float:
    return box.state.orientation.yaw_pitch_roll[0]


YAWS_DEG = list(range(-180, 180, 15))


@pytest.mark.parametrize("tractor_first", [True, False])
@pytest.mark.parametrize("yaw_deg", YAWS_DEG)
def test_merged_box_keeps_the_heading(yaw_deg: int, tractor_first: bool) -> None:
    """A tractor unit and a trailer in a straight line give a box with their heading, not the opposite one."""
    yaw = math.radians(yaw_deg)
    merged = _merge_tractor_and_trailer(yaw, tractor_first=tractor_first)

    assert _yaw_difference(_yaw(merged), yaw) < math.radians(0.1)

    # the footprint covers both boxes
    width, length, _ = merged.state.size
    front_to_trailer_center = TRAILER_LENGTH / 2 + TRACTOR_LENGTH - 2 * OVERLAP
    assert length == pytest.approx(TRAILER_LENGTH / 2 + front_to_trailer_center, abs=1e-6)
    assert width == pytest.approx(TRAILER_WIDTH, abs=1e-6)
    center_x = TRAILER_CENTER[0] + (front_to_trailer_center - TRAILER_LENGTH / 2) / 2 * math.cos(yaw)
    center_y = TRAILER_CENTER[1] + (front_to_trailer_center - TRAILER_LENGTH / 2) / 2 * math.sin(yaw)
    assert np.allclose(merged.state.position[:2], (center_x, center_y), atol=1e-6)

    # the merged box takes the velocity of the longer box, and it has to drive forward with it
    velocity_yaw = math.atan2(merged.state.velocity[1], merged.state.velocity[0])
    assert _yaw_difference(_yaw(merged), velocity_yaw) < math.radians(0.1)


@pytest.mark.parametrize("articulation_deg", [-60, -30, -10, 10, 30, 60])
@pytest.mark.parametrize("yaw_deg", YAWS_DEG)
def test_merged_box_keeps_the_heading_in_a_turn(yaw_deg: int, articulation_deg: int) -> None:
    """With the tractor unit turned against the trailer, the box heads between the two, not backwards."""
    trailer_yaw = math.radians(yaw_deg)
    articulation = math.radians(articulation_deg)
    merged = _merge_tractor_and_trailer(trailer_yaw, articulation=articulation)

    tolerance = math.radians(0.1)
    assert _yaw_difference(_yaw(merged), trailer_yaw) < abs(articulation) + tolerance
    assert _yaw_difference(_yaw(merged), trailer_yaw + articulation) < abs(articulation) + tolerance


@pytest.mark.parametrize(
    ("tractor_z_and_height", "trailer_z_and_height", "expected_bottom", "expected_top"),
    [
        # both stand on z = 0, the trailer is higher
        ((1.5, 3.0), (2.0, 4.0), 0.0, 4.0),
        # a box trailer annotated from above its wheels
        ((2.15, 3.76), (2.38, 3.79), 0.27, 4.275),
        # a low flatbed trailer behind a high tractor unit
        ((2.53, 3.72), (1.5, 1.68), 0.66, 4.39),
        # the trailer box is inside the height range of the tractor unit
        ((2.0, 4.0), (2.0, 1.0), 0.0, 4.0),
    ],
)
@pytest.mark.parametrize("tractor_first", [True, False])
def test_merged_box_spans_the_bottoms_and_tops(
    tractor_z_and_height: Tuple[float, float],
    trailer_z_and_height: Tuple[float, float],
    expected_bottom: float,
    expected_top: float,
    tractor_first: bool,
) -> None:
    """The merged box reaches from the lowest bottom to the highest top of the two boxes."""
    merged = _merge_tractor_and_trailer(
        math.radians(20.0),
        tractor_z_and_height=tractor_z_and_height,
        trailer_z_and_height=trailer_z_and_height,
        tractor_first=tractor_first,
    )

    center_z = merged.state.position[2]
    height = merged.state.size[2]
    assert center_z - height / 2 == pytest.approx(expected_bottom, abs=1e-6)
    assert center_z + height / 2 == pytest.approx(expected_top, abs=1e-6)
