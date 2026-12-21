# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Preparing frames in worker processes gives the same samples as the serial loop."""

import math
import os
import unittest
from unittest import mock

import numpy as np
from perception_eval.common.label import AutowareLabel
from perception_eval.evaluation.metrics.detection.config import AdvancedDetectionMetricsConfig
from perception_eval.evaluation.metrics.detection.suite import _prepare_workers
from perception_eval.evaluation.metrics.detection.suite import AdvancedDetectionSuite

from .test_suite_map import _frame
from .test_suite_map import _object
from .test_suite_map import _road_map
from .test_suite_map import _StubProvider
from .test_suite_map import SECTION
from .test_suite_map import TARGET_LABELS


def _frames(n: int):
    frames = []
    for i in range(n):
        gt = [
            _object(10.0 + i, 0.5 * (i % 5), AutowareLabel.CAR),
            _object(25.0, -2.0 + 0.2 * i, AutowareLabel.PEDESTRIAN, size=(0.6, 0.6, 1.7)),
        ]
        est = [
            _object(10.2 + i, 0.5 * (i % 5), AutowareLabel.CAR, 0.9, yaw=math.pi - 0.05 * i),
            _object(30.0 - 0.3 * i, 1.0, AutowareLabel.PEDESTRIAN, 0.7, size=(0.6, 0.6, 1.7)),
        ]
        frames.append(_frame(str(i), est, gt))
    return frames


def _assert_same(test: unittest.TestCase, a, b) -> None:
    test.assertEqual(a.counts, b.counts)
    test.assertEqual(a.warnings, b.warnings)
    test.assertEqual(len(a.frames), len(b.frames))
    for fa, fb in zip(a.frames, b.frames):
        for field in ("pred_boxes", "pred_scores", "pred_labels", "gt_boxes", "gt_labels", "gt_ttc", "pred_ttc"):
            np.testing.assert_array_equal(getattr(fa.sample, field), getattr(fb.sample, field))
        test.assertEqual(fa.available, fb.available)
        for key in fa.pred_masks:
            np.testing.assert_array_equal(fa.pred_masks[key], fb.pred_masks[key])
            np.testing.assert_array_equal(fa.gt_masks[key], fb.gt_masks[key])


class TestParallelPrepare(unittest.TestCase):
    def setUp(self):
        self.config = AdvancedDetectionMetricsConfig.from_dict(SECTION, TARGET_LABELS)
        self.frames = _frames(40)

    def _prepare(self, workers: str):
        with mock.patch.dict(os.environ, {"PERCEPTION_EVAL_PREPARE_WORKERS": workers}):
            suite = AdvancedDetectionSuite(self.config, map_provider=_StubProvider(_road_map()))
            return suite.prepare(self.frames, TARGET_LABELS)

    def test_parallel_equals_serial(self):
        serial = self._prepare("1")
        parallel = self._prepare("4")
        self.assertTrue(np.isfinite(np.concatenate([f.sample.pred_ttc for f in serial.frames])).any())
        _assert_same(self, serial, parallel)

    def test_worker_count(self):
        with mock.patch.dict(os.environ, {"PERCEPTION_EVAL_PREPARE_WORKERS": "16"}):
            self.assertEqual(_prepare_workers(40), 5)  # at least 8 frames per worker
            self.assertEqual(_prepare_workers(7), 1)
        with mock.patch.dict(os.environ, {"PERCEPTION_EVAL_PREPARE_WORKERS": "", "DLR2_SCORE_WORKERS": "3"}):
            self.assertEqual(_prepare_workers(100), 3)
