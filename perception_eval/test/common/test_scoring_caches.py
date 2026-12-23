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

"""Caches added for scoring speed: TransformDict inverses and content_id, DynamicObject footprint and BEV distance.

Every cached value must equal the uncached computation, and must be recomputed after the state it depends on
changed."""

from __future__ import annotations

from copy import deepcopy
import math
import pickle
from typing import Tuple

import numpy as np
from perception_eval.common import DynamicObject
from perception_eval.common.label import AutowareLabel
from perception_eval.common.label import Label
from perception_eval.common.schema import FrameID
from perception_eval.common.shape import Shape
from perception_eval.common.shape import ShapeType
from perception_eval.common.transform import HomogeneousMatrix
from perception_eval.common.transform import TransformDict
from pyquaternion import Quaternion
import pytest
from shapely.geometry import Polygon


def _ego_to_map(x: float, y: float, yaw: float) -> HomogeneousMatrix:
    return HomogeneousMatrix(
        (x, y, 0.5), Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw), src=FrameID.BASE_LINK, dst=FrameID.MAP
    )


def _inverse_transform(matrix: HomogeneousMatrix, position: Tuple[float, float, float]) -> np.ndarray:
    """MAP -> BASE_LINK computed directly, without TransformDict."""
    return (np.linalg.inv(matrix.matrix) @ np.append(np.asarray(position, dtype=float), 1.0))[:3]


def _object(position, yaw: float = 0.3, frame_id: FrameID = FrameID.MAP, polygon: bool = False) -> DynamicObject:
    if polygon:
        shape = Shape(
            shape_type=ShapeType.POLYGON,
            size=(4.0, 2.0, 1.5),
            footprint=Polygon([(2.0, 1.0, 0.0), (-2.0, 1.5, 0.0), (-2.5, -1.0, 0.0), (1.5, -1.2, 0.0)]),
        )
    else:
        shape = Shape(shape_type=ShapeType.BOUNDING_BOX, size=(4.5, 1.9, 1.6))
    return DynamicObject(
        unix_time=100,
        frame_id=frame_id,
        position=position,
        orientation=Quaternion(axis=[0.0, 0.0, 1.0], angle=yaw),
        shape=shape,
        semantic_score=0.9,
        semantic_label=Label(AutowareLabel.CAR, "car", []),
        velocity=(1.0, 0.0, 0.0),
        uuid="car-0",
    )


# --- TransformDict -------------------------------------------------------------------------------


def test_inverse_transform_equals_direct_inverse() -> None:
    matrix = _ego_to_map(10.0, -4.0, 0.7)
    transforms = TransformDict(matrix)
    rng = np.random.default_rng(0)
    for _ in range(20):
        position = tuple(rng.uniform(-50.0, 50.0, 3))
        expected = _inverse_transform(matrix, position)
        # the first call fills the inverse cache, the second one reads it
        for _ in range(2):
            np.testing.assert_allclose(
                transforms.transform((FrameID.MAP, FrameID.BASE_LINK), position), expected, atol=1e-9
            )


def test_inverse_cache_invalidated_by_setitem() -> None:
    transforms = TransformDict(_ego_to_map(10.0, -4.0, 0.7))
    position = (3.0, 2.0, 1.0)
    transforms.transform((FrameID.MAP, FrameID.BASE_LINK), position)  # cached inverse

    moved = _ego_to_map(-7.0, 1.0, -1.2)
    transforms[(FrameID.BASE_LINK, FrameID.MAP)] = moved
    np.testing.assert_allclose(
        transforms.transform((FrameID.MAP, FrameID.BASE_LINK), position),
        _inverse_transform(moved, position),
        atol=1e-9,
    )


def test_inverse_cache_invalidated_by_delitem() -> None:
    transforms = TransformDict(_ego_to_map(10.0, -4.0, 0.7))
    transforms.transform((FrameID.MAP, FrameID.BASE_LINK), (1.0, 1.0, 1.0))  # cached inverse
    del transforms[(FrameID.BASE_LINK, FrameID.MAP)]
    with pytest.raises(KeyError):
        transforms.transform((FrameID.MAP, FrameID.BASE_LINK), (1.0, 1.0, 1.0))


def test_inverse_cache_is_not_part_of_the_dict() -> None:
    matrix = _ego_to_map(10.0, -4.0, 0.7)
    transforms = TransformDict(matrix)
    before = (list(transforms.keys()), transforms.serialization(), len(transforms))
    transforms.transform((FrameID.MAP, FrameID.BASE_LINK), (1.0, 1.0, 1.0))
    assert (list(transforms.keys()), transforms.serialization(), len(transforms)) == before
    assert transforms.get((FrameID.MAP, FrameID.BASE_LINK)) is None
    restored = pickle.loads(pickle.dumps(transforms))
    assert list(restored.keys()) == list(transforms.keys())


def test_content_id_equal_for_equal_values() -> None:
    transforms = TransformDict([_ego_to_map(10.0, -4.0, 0.7)])
    content_id = transforms.content_id
    assert transforms.content_id == content_id  # stable
    assert deepcopy(transforms).content_id == content_id
    assert pickle.loads(pickle.dumps(transforms)).content_id == content_id
    assert TransformDict(_ego_to_map(10.0, -4.0, 0.7)).content_id == content_id  # built separately
    assert TransformDict(_ego_to_map(10.0, -4.0, 0.71)).content_id != content_id
    assert TransformDict().content_id != content_id


def test_content_id_changes_with_setitem_and_delitem() -> None:
    transforms = TransformDict([_ego_to_map(10.0, -4.0, 0.7)])
    original = transforms.content_id
    copied = deepcopy(transforms)

    transforms[(FrameID.BASE_LINK, FrameID.MAP)] = _ego_to_map(11.0, -4.0, 0.7)
    changed = transforms.content_id
    assert changed != original
    assert copied.content_id == original  # the copy did not change

    transforms[(FrameID.BASE_LINK, FrameID.MAP)] = _ego_to_map(10.0, -4.0, 0.7)
    assert transforms.content_id == original  # same values again

    del transforms[(FrameID.BASE_LINK, FrameID.MAP)]
    assert transforms.content_id not in (original, changed)
    assert transforms.content_id == TransformDict().content_id


# --- DynamicObject.get_distance_bev ---------------------------------------------------------------


def _expected_distance(obj: DynamicObject, matrix: HomogeneousMatrix) -> float:
    position = _inverse_transform(matrix, obj.state.position)
    return math.hypot(position[0], position[1])


def test_distance_bev_cached_equals_uncached() -> None:
    matrix = _ego_to_map(10.0, -4.0, 0.7)
    transforms = TransformDict(matrix)
    rng = np.random.default_rng(1)
    objects = [_object(tuple(rng.uniform(-80.0, 80.0, 3))) for _ in range(30)]
    for _ in range(3):  # first call computes, later calls (also with a copy) read the cache
        for obj in objects:
            assert obj.get_distance_bev(transforms) == pytest.approx(_expected_distance(obj, matrix), abs=1e-9)
            assert obj.get_distance_bev(deepcopy(transforms)) == obj.get_distance_bev(transforms)


def test_distance_bev_recomputed_after_the_transform_changes() -> None:
    matrix = _ego_to_map(10.0, -4.0, 0.7)
    transforms = TransformDict(matrix)
    obj = _object((30.0, 5.0, 0.0))
    obj.get_distance_bev(transforms)

    moved = _ego_to_map(40.0, 0.0, 0.0)
    transforms[(FrameID.BASE_LINK, FrameID.MAP)] = moved
    assert obj.get_distance_bev(transforms) == pytest.approx(_expected_distance(obj, moved), abs=1e-9)
    assert obj.get_distance_bev(TransformDict(matrix)) == pytest.approx(_expected_distance(obj, matrix), abs=1e-9)


def test_distance_bev_recomputed_after_the_position_changes() -> None:
    matrix = _ego_to_map(10.0, -4.0, 0.7)
    transforms = TransformDict(matrix)
    obj = _object((30.0, 5.0, 0.0))
    obj.get_distance_bev(transforms)

    obj.state.position = (-20.0, 12.0, 0.0)
    assert obj.get_distance_bev(transforms) == pytest.approx(_expected_distance(obj, matrix), abs=1e-9)
    obj.state = _object((1.0, 2.0, 0.0)).state  # a new state (e.g. interpolation)
    assert obj.get_distance_bev(transforms) == pytest.approx(_expected_distance(obj, matrix), abs=1e-9)
    # a numpy position is not cached, but must still be right
    obj.state.position = np.array([5.0, 6.0, 0.0])
    assert obj.get_distance_bev(transforms) == pytest.approx(_expected_distance(obj, matrix), abs=1e-9)


def test_distance_bev_not_shared_between_objects() -> None:
    transforms = TransformDict(_ego_to_map(0.0, 0.0, 0.0))
    near, far = _object((1.0, 0.0, 0.0)), _object((50.0, 0.0, 0.0))
    assert near.get_distance_bev(transforms) == pytest.approx(1.0)
    assert far.get_distance_bev(transforms) == pytest.approx(50.0)
    copied = deepcopy(near)
    copied.state.position = (7.0, 0.0, 0.0)
    assert copied.get_distance_bev(transforms) == pytest.approx(7.0)
    assert near.get_distance_bev(transforms) == pytest.approx(1.0)


def test_distance_bev_in_base_link() -> None:
    obj = _object((3.0, 4.0, 10.0), frame_id=FrameID.BASE_LINK)
    assert obj.get_distance_bev() == pytest.approx(5.0)


# --- DynamicObject.get_footprint ------------------------------------------------------------------


def _same_polygon(actual: Polygon, expected: Polygon) -> bool:
    return list(actual.exterior.coords) == list(expected.exterior.coords)


@pytest.mark.parametrize("polygon", [False, True])
def test_footprint_cached_equals_uncached(polygon: bool) -> None:
    obj = _object((12.0, -3.0, 0.5), yaw=1.1, polygon=polygon)
    for scale in (1.0, 1.0, 1.5, 1.0):
        assert _same_polygon(obj.get_footprint(scale), obj._compute_footprint(scale))
    assert obj.get_footprint() is obj.get_footprint()  # reused


def test_footprint_recomputed_after_the_state_changes() -> None:
    obj = _object((12.0, -3.0, 0.5), yaw=1.1)
    first = obj.get_footprint()

    obj.state.position = (20.0, 1.0, 0.5)
    moved = obj.get_footprint()
    assert not _same_polygon(moved, first)
    assert _same_polygon(moved, obj._compute_footprint(1.0))

    obj.state.orientation = Quaternion(axis=[0.0, 0.0, 1.0], angle=-0.4)
    assert _same_polygon(obj.get_footprint(), obj._compute_footprint(1.0))

    obj.state.shape = Shape(shape_type=ShapeType.BOUNDING_BOX, size=(1.0, 1.0, 1.0))
    small = obj.get_footprint()
    assert _same_polygon(small, obj._compute_footprint(1.0))
    assert small.area == pytest.approx(1.0)

    obj.state = _object((-5.0, -5.0, 0.0), yaw=0.2).state  # a new state (e.g. interpolation)
    assert _same_polygon(obj.get_footprint(), obj._compute_footprint(1.0))


def test_footprint_not_shared_between_copies() -> None:
    obj = _object((12.0, -3.0, 0.5))
    obj.get_footprint()
    copied = deepcopy(obj)
    copied.state.position = (0.0, 0.0, 0.5)
    assert _same_polygon(copied.get_footprint(), copied._compute_footprint(1.0))
    assert _same_polygon(obj.get_footprint(), obj._compute_footprint(1.0))
