# Copyright 2022 TIER IV, Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

from perception_eval.common.shape import Shape
from perception_eval.common.shape import ShapeType
from perception_eval.common.state import ObjectState
from shapely.geometry import Polygon


class TestShape(unittest.TestCase):
    def test_from_value(self):
        """`ShapeType.from_value` returns the member, not its name."""
        for value, expected in (("bounding_box", ShapeType.BOUNDING_BOX), ("polygon", ShapeType.POLYGON)):
            with self.subTest(value=value):
                self.assertIs(ShapeType.from_value(value), expected)
        with self.assertRaises(ValueError):
            ShapeType.from_value("cylinder")

    def test_shape_type_in_string(self):
        """A shape built from the type in string is the same as the one built from the member."""
        box = Shape("bounding_box", (1.0, 2.0, 3.0))
        self.assertIs(box.type, ShapeType.BOUNDING_BOX)
        self.assertTrue(box.footprint.equals(Shape(ShapeType.BOUNDING_BOX, (1.0, 2.0, 3.0)).footprint))

        footprint = Polygon([(1.0, 1.0, 0.0), (-1.0, 1.0, 0.0), (-1.0, -1.0, 0.0), (1.0, 1.0, 0.0)])
        self.assertIs(Shape("polygon", (0.0, 0.0, 3.0), footprint).type, ShapeType.POLYGON)

    def test_serialization_round_trip(self):
        """A deserialized shape keeps its type and can be serialized again."""
        footprint = Polygon([(1.0, 1.0, 0.0), (-1.0, 1.0, 0.0), (-1.0, -1.0, 0.0), (1.0, 1.0, 0.0)])
        for shape in (
            Shape(ShapeType.BOUNDING_BOX, (1.0, 2.0, 3.0)),
            Shape(ShapeType.POLYGON, (0.0, 0.0, 3.0), footprint),
        ):
            with self.subTest(shape_type=shape.type):
                data = shape.serialization()
                restored = Shape.deserialization(data)
                self.assertIs(restored.type, shape.type)
                self.assertEqual(restored.serialization(), data)

                state = ObjectState(position=(1.0, 2.0, 3.0), shape=shape)
                restored_state = ObjectState.deserialization(state.serialization())
                self.assertIs(restored_state.shape_type, shape.type)
