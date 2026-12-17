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


from collections import defaultdict
from pathlib import Path
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

from perception_eval.common import ObjectType
from perception_eval.common.dataset import FrameGroundTruth
from perception_eval.common.label import LabelType
from perception_eval.config import PerceptionEvaluationConfig
from perception_eval.evaluation.matching import MatchingMode
from perception_eval.evaluation.matching.objects_filter import divide_objects
from perception_eval.evaluation.matching.objects_filter import divide_objects_to_num
from perception_eval.evaluation.matching.objects_filter import filter_nuscene_object_results
from perception_eval.evaluation.matching.objects_filter import filter_object_results
from perception_eval.evaluation.matching.objects_filter import filter_objects
from perception_eval.evaluation.metrics import MetricsScore
from perception_eval.evaluation.metrics.detection.frame import DetectionFrame
from perception_eval.evaluation.result.perception_frame_config import CriticalObjectFilterConfig
from perception_eval.evaluation.result.perception_frame_config import PerceptionPassFailConfig
from perception_eval.evaluation.result.perception_frame_result import PerceptionFrameResult
from perception_eval.util.aggregation_results import accumulate_nuscene_results
from perception_eval.visualization import PerceptionVisualizer2D
from perception_eval.visualization import PerceptionVisualizer3D
from perception_eval.visualization import PerceptionVisualizerType
from perception_eval.visualization.detection_confusion_matrix import DetectionConfusionMatrix

from ._evaluation_manager_base import _EvaluationManagerBase
from ..evaluation.result.object_result import DynamicObjectWithPerceptionResult
from ..evaluation.result.object_result_matching import get_object_results
from ..evaluation.result.object_result_matching import NuscenesObjectMatcher


class PerceptionEvaluationManager(_EvaluationManagerBase):
    """A manager class to evaluate perception task.

    Attributes:
        evaluator_config (PerceptionEvaluatorConfig): Configuration for perception evaluation.
        ground_truth_frames (List[FrameGroundTruth]): Ground truth frames from datasets
        target_labels (List[LabelType]): List of target labels.
        frame_results (List[PerceptionFrameResult]): Perception results list at each frame.
        visualizer (Optional[PerceptionVisualizerType]): Visualization class for perception result.
            If `self.evaluation_task.is_2d()=True`, this is None.

    Args:
        evaluator_config (PerceptionEvaluatorConfig): Configuration for perception evaluation.
        load_ground_truth (bool): Whether to automatically load ground truth annotations during initialization.
    Defaults to True. Set to False if you prefer to handle ground truth loading manually — for example, in the Autoware ML evaluation pipeline.
        output_dir: Main directory to save any artifacts from running metrics.
    """

    def __init__(
        self,
        evaluation_config: PerceptionEvaluationConfig,
        load_ground_truth: bool = True,
        metric_output_dir: Optional[str] = None,
    ) -> None:
        super().__init__(evaluation_config=evaluation_config, load_ground_truth=load_ground_truth)
        self.frame_results: List[PerceptionFrameResult] = []
        self.__visualizer = (
            PerceptionVisualizer2D(self.evaluator_config)
            if self.evaluation_task.is_2d()
            else PerceptionVisualizer3D(self.evaluator_config)
        )
        self._metric_output_dir = Path(metric_output_dir) if metric_output_dir is not None else None

    @property
    def target_labels(self) -> List[LabelType]:
        return self.evaluator_config.target_labels

    @property
    def metrics_config(self):
        return self.evaluator_config.metrics_config

    @property
    def visualizer(self) -> PerceptionVisualizerType:
        return self.__visualizer

    @property
    def metric_output_dir(self) -> Path:
        return self._metric_output_dir

    def preprocess_object_results(
        self,
        unix_time: int,
        ground_truth_now_frame: FrameGroundTruth,
        estimated_objects: List[ObjectType],
        critical_object_filter_config: CriticalObjectFilterConfig,
        frame_pass_fail_config: PerceptionPassFailConfig,
    ) -> PerceptionFrameResult:
        """Preprocess perception result at current frame without appending to `self.frame_results`."""

        # Filter estimated and ground truth objects
        filtered_estimated_objects, filtered_ground_truth = self.filter_objects(
            estimated_objects, ground_truth_now_frame
        )
        # Snapshot the filtered objects (before any matching) for the advanced detection metrics
        detection_frame = self._build_detection_frame(filtered_estimated_objects, filtered_ground_truth)

        # Match for detection metrics (Based on matching policy)
        nuscene_object_results = (
            self.match_nuscene_objects(filtered_estimated_objects, filtered_ground_truth)
            if self.metrics_config.detection_config
            else None
        )

        # Match for tracking, prediction, classification (Based on shortest distance)
        # TODO(vividf): Remove this after using nuscene_object_results for all metrics
        shortest_distance_matching = any(
            [
                self.metrics_config.tracking_config,
                self.metrics_config.prediction_config,
                self.metrics_config.classification_config,
            ]
        )
        object_results = (
            self.match_objects(filtered_estimated_objects, filtered_ground_truth)
            if shortest_distance_matching
            else None
        )

        # Validate that at least one matching method was performed
        if nuscene_object_results is None and object_results is None:
            raise ValueError(
                "No object matching performed. At least one metric configuration "
                "(detection, tracking, prediction, or classification) must be enabled."
            )

        filtered_ground_truth.objects = filter_objects(
            filtered_ground_truth.objects,
            is_gt=True,
            transforms=filtered_ground_truth.transforms,
            **critical_object_filter_config.filtering_params,
        )

        if nuscene_object_results is not None:
            # Filter objects by critical object filter config
            nuscene_object_results = filter_nuscene_object_results(
                nuscene_object_results,
                transforms=filtered_ground_truth.transforms,
                **critical_object_filter_config.filtering_params,
            )

        if object_results is not None:
            # Filter objects by critical object filter config
            object_results: List[DynamicObjectWithPerceptionResult] = filter_object_results(
                object_results,
                transforms=filtered_ground_truth.transforms,
                **critical_object_filter_config.filtering_params,
            )

        # Note: Since tracking will have detection_config and tracking_config,
        # We will have both nuscene_object_results and object_results for tracking.
        # For other metrics, we will have either nuscene_object_results or object_results.
        # TODO(vividf): Once we have nuscene_object_results for all metrics,
        # we can remove object_results.

        # Create PerceptionFrameResult
        return PerceptionFrameResult(
            object_results=object_results,
            nuscene_object_results=nuscene_object_results,
            frame_ground_truth=filtered_ground_truth,
            metrics_config=self.metrics_config,
            critical_object_filter_config=critical_object_filter_config,
            frame_pass_fail_config=frame_pass_fail_config,
            unix_time=unix_time,
            target_labels=self.target_labels,
            detection_frame=detection_frame,
        )

    def evaluate_perception_frame(
        self,
        perception_frame_result: PerceptionFrameResult,
        previous_perception_frame_result: PerceptionFrameResult = None,
    ) -> PerceptionFrameResult:
        """Evaluate perception frame result."""
        if previous_perception_frame_result is not None:
            perception_frame_result.evaluate_perception_frame(previous_result=previous_perception_frame_result)
        else:
            perception_frame_result.evaluate_perception_frame()

        return perception_frame_result

    def add_frame_result(
        self,
        unix_time: int,
        ground_truth_now_frame: FrameGroundTruth,
        estimated_objects: List[ObjectType],
        critical_object_filter_config: CriticalObjectFilterConfig,
        frame_pass_fail_config: PerceptionPassFailConfig,
    ) -> PerceptionFrameResult:
        """Get perception result at current frame.

        Evaluated result is appended to `self.frame_results`.

        TODO:
        - Arrange `CriticalObjectFilterConfig` and `PerceptionPassFailConfig` to `PerceptionFrameConfig`.
        - Allow input `PerceptionFrameConfig` is None.

        Args:
            unix_time (int): Unix timestamp [us].
            ground_truth_now_frame (FrameGroundTruth): FrameGroundTruth instance that has the closest
                timestamp with `unix_time`.
            estimated_objects (List[ObjectType]): Estimated objects list.
            critical_object_filter_config (CriticalObjectFilterConfig): Parameter config to filter objects.
            frame_pass_fail_config (PerceptionPassFailConfig):Parameter config to evaluate pass/fail.

        Returns:
            PerceptionFrameResult: Evaluation result.
        """
        # Filter estimated and ground truth objects
        filtered_estimated_objects, filtered_ground_truth = self.filter_objects(
            estimated_objects, ground_truth_now_frame
        )
        # Snapshot the filtered objects (before any matching) for the advanced detection metrics
        detection_frame = self._build_detection_frame(filtered_estimated_objects, filtered_ground_truth)

        # Match objects based on enabled metrics
        nuscene_object_results = None
        object_results = None

        # Match for detection metrics (Based on matching policy)
        if self.metrics_config.detection_config:
            nuscene_object_results = self.match_nuscene_objects(filtered_estimated_objects, filtered_ground_truth)

        # Match for tracking, prediction, classification, fp_validation (Based on shortest distance)
        # fp_validation is enabled when no metrics_config is provided.
        # TODO(vividf): Remove this after using nuscene_object_results for all metrics
        shortest_distance_matching = any(
            [
                self.metrics_config.tracking_config,
                self.metrics_config.prediction_config,
                self.metrics_config.classification_config,
            ]
        ) or not any(  # If no metrics_config is provided, enable shortest_distance_matching for fp_validation
            [
                self.metrics_config.detection_config,
                self.metrics_config.tracking_config,
                self.metrics_config.prediction_config,
                self.metrics_config.classification_config,
            ]
        )
        if shortest_distance_matching:
            object_results = self.match_objects(filtered_estimated_objects, filtered_ground_truth)

        # Validate that at least one matching method was performed
        if nuscene_object_results is None and object_results is None:
            raise ValueError(
                "No object matching performed. At least one metric configuration "
                "(detection, tracking, prediction, classification, or fp_validation) must be enabled."
            )

        # Note: Since tracking will have detection_config and tracking_config,
        # We will have both nuscene_object_results and object_results for tracking.
        # For other metrics, we will have either nuscene_object_results or object_results.
        # TODO(vividf): Once we have nuscene_object_results for all metrics,
        # we can remove object_results.

        # Create PerceptionFrameResult
        perception_frame_result = PerceptionFrameResult(
            object_results=object_results,
            nuscene_object_results=nuscene_object_results,
            frame_ground_truth=filtered_ground_truth,
            metrics_config=self.metrics_config,
            critical_object_filter_config=critical_object_filter_config,
            frame_pass_fail_config=frame_pass_fail_config,
            unix_time=unix_time,
            target_labels=self.target_labels,
            detection_frame=detection_frame,
        )

        if self.frame_results:
            perception_frame_result.evaluate_frame(previous_result=self.frame_results[-1])
        else:
            perception_frame_result.evaluate_frame()

        self.frame_results.append(perception_frame_result)
        return perception_frame_result

    def _build_detection_frame(
        self, estimated_objects: List[ObjectType], frame_ground_truth: FrameGroundTruth
    ) -> Optional[DetectionFrame]:
        """Snapshot the metrics-filtered objects for the opt-in advanced detection metrics.

        Returns ``None`` unless ``advanced_detection_metrics`` is configured for a 3D task. The
        ground truths are copied into a tuple here because ``PerceptionFrameResult.evaluate_frame``
        later replaces ``frame_ground_truth.objects`` with the critical-filtered subset.
        """
        detection_config = self.metrics_config.detection_config
        if (
            detection_config is None
            or getattr(detection_config, "advanced_detection_metrics", None) is None
            or not self.evaluation_task.is_3d()
        ):
            return None
        return DetectionFrame(
            frame_name=frame_ground_truth.frame_name,
            unix_time=frame_ground_truth.unix_time,
            scene_id=getattr(frame_ground_truth, "scene_id", None),
            estimated_objects=tuple(estimated_objects),
            ground_truth_objects=tuple(frame_ground_truth.objects),
            transforms=frame_ground_truth.transforms,
        )

    def filter_objects(
        self, estimated_objects: List[ObjectType], frame_ground_truth: FrameGroundTruth
    ) -> Tuple[List[ObjectType], FrameGroundTruth]:
        """
        Apply spatial and semantic filters to estimated and ground truth objects.

        Args:
            estimated_objects (List[ObjectType]): The list of estimated perception objects.
            frame_ground_truth (FrameGroundTruth): The ground truth objects and transformation for the current frame.

        Returns:
            filtered_estimated_objects (List[ObjectType]): Filtered list of estimated objects.
            filtered_frame_ground_truth (FrameGroundTruth): Ground truth frame with filtered objects.
        """
        estimated_objects = filter_objects(
            dynamic_objects=estimated_objects,
            is_gt=False,
            transforms=frame_ground_truth.transforms,
            **self.filtering_params,
        )

        frame_ground_truth.objects = filter_objects(
            dynamic_objects=frame_ground_truth.objects,
            is_gt=True,
            transforms=frame_ground_truth.transforms,
            **self.filtering_params,
        )

        return estimated_objects, frame_ground_truth

    def match_nuscene_objects(
        self,
        estimated_objects: List[ObjectType],
        frame_ground_truth: FrameGroundTruth,
    ) -> Dict[MatchingMode, Dict[LabelType, Dict[float, List[DynamicObjectWithPerceptionResult]]]]:
        """
        Perform NuScenes-style matching between estimated and ground truth objects.

        This function matches estimated and ground truth objects using configurable matching modes
        (e.g., center distance, IoU) and multiple thresholds, producing results categorized by (mode, threshold).

        Args:
            estimated_objects (List[ObjectType]): Filtered estimated perception objects.
            frame_ground_truth (FrameGroundTruth): Filtered ground truth objects and transformations for the current frame.

        Returns:
            nuscene_object_results (Dict[MatchingMode, Dict[LabelType, Dict[float, List[DynamicObjectWithPerceptionResult]]]):
                A nested dictionary mapping from matching mode → label → threshold
                to a list of matched object results.
        """

        matcher = NuscenesObjectMatcher(
            evaluation_task=self.evaluation_task,
            metrics_config=self.metrics_config,
            matching_label_policy=self.evaluator_config.label_params["matching_label_policy"],
            transforms=frame_ground_truth.transforms,
            matching_class_agnostic_fps=self.evaluator_config.label_params["matching_class_agnostic_fps"],
            shape_duplicate_distance=self.evaluator_config.label_params.get("shape_duplicate_distance"),
        )
        return matcher.match(estimated_objects, frame_ground_truth.objects)

    def match_objects(
        self, estimated_objects: List[ObjectType], frame_ground_truth: FrameGroundTruth
    ) -> List[DynamicObjectWithPerceptionResult]:
        """
        Perform flat one-to-one matching between estimated and ground truth objects.

        This function matches estimated and ground truth objects into a flat list format
        without categorizing by matching modes or thresholds.

        Args:
            estimated_objects (List[ObjectType]): Filtered estimated perception objects.
            frame_ground_truth (FrameGroundTruth): Filtered ground truth objects and transformations for the current frame.

        Returns:
            object_results (List[DynamicObjectWithPerceptionResult]):
                List of matched objects.
        """

        object_results: List[DynamicObjectWithPerceptionResult] = get_object_results(
            evaluation_task=self.evaluation_task,
            estimated_objects=estimated_objects,
            ground_truth_objects=frame_ground_truth.objects,
            target_labels=self.target_labels,
            matching_label_policy=self.evaluator_config.label_params["matching_label_policy"],
            matchable_thresholds=self.filtering_params["max_matchable_radii"],
            transforms=frame_ground_truth.transforms,
            uuid_matching_first=self.filtering_params["uuid_matching_first"],
            shape_duplicate_distance=self.evaluator_config.label_params.get("shape_duplicate_distance"),
        )

        if self.evaluator_config.filtering_params.get("target_uuids"):
            object_results = filter_object_results(
                object_results=object_results,
                transforms=frame_ground_truth.transforms,
                target_uuids=self.filtering_params["target_uuids"],
            )

        return object_results

    def get_scene_result(self) -> MetricsScore:
        """Evaluate metrics score thorough a scene.

        Returns:
            scene_metrics_score (MetricsScore): MetricsScore instance.
        """
        # Gather objects from frame results
        target_labels: List[LabelType] = self.target_labels

        # aggregated results from each frame
        aggregated_object_results_dict: Dict[LabelType, List[List[DynamicObjectWithPerceptionResult]]] = {
            label: [] for label in target_labels
        }

        # TODO(vividf): We can implement 'aggregated_object_results_dict' after refactor tracking.
        # aggregated_nuscene_object_results_dict: Dict[
        #     MatchingMode, Dict[LabelType, Dict[float, List[List[DynamicObjectWithPerceptionResult]]]]
        # ] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

        flattened_nuscene_object_results_dict: Dict[
            MatchingMode, Dict[LabelType, Dict[float, List[DynamicObjectWithPerceptionResult]]]
        ] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

        aggregated_num_gt = {label: 0 for label in target_labels}
        used_frame: List[int] = []
        detection_frames: List[DetectionFrame] = []

        for frame in self.frame_results:
            if getattr(frame, "detection_frame", None) is not None:
                detection_frames.append(frame.detection_frame)
            object_results_dict = None
            if frame.object_results is not None:
                object_results_dict: Dict[LabelType, List[DynamicObjectWithPerceptionResult]] = divide_objects(
                    frame.object_results, target_labels
                )
            num_gt_dict = divide_objects_to_num(frame.frame_ground_truth.objects, target_labels)

            for label in target_labels:
                if object_results_dict is not None:
                    aggregated_object_results_dict[label].append(object_results_dict[label])
                aggregated_num_gt[label] += num_gt_dict[label]

            # Only aggregate nuscene_object_results if detection_config exists and frame has nuscene_object_results
            if (
                self.evaluator_config.metrics_config.detection_config is not None
                and frame.nuscene_object_results is not None
            ):
                accumulate_nuscene_results(flattened_nuscene_object_results_dict, frame.nuscene_object_results)

            used_frame.append(int(frame.frame_name))

        scene_metrics_score: MetricsScore = MetricsScore(
            config=self.metrics_config,
            used_frame=used_frame,
        )

        # Classification
        if self.evaluator_config.metrics_config.classification_config is not None:
            scene_metrics_score.evaluate_classification(aggregated_object_results_dict, aggregated_num_gt)

        # Detection
        if self.evaluator_config.metrics_config.detection_config is not None:
            scene_metrics_score.evaluate_detection(flattened_nuscene_object_results_dict, aggregated_num_gt)
            # Opt-in driving-aware metrics over the ordered frames (no-op when not configured)
            scene_metrics_score.evaluate_advanced_detection(detection_frames)
            if self.metric_output_dir is not None:
                detection_confusion_matrix = DetectionConfusionMatrix(output_dir=self._metric_output_dir)
                # Draw confusion matrices
                detection_confusion_matrix(
                    nuscene_object_results=flattened_nuscene_object_results_dict, num_ground_truth=aggregated_num_gt
                )

        # Tracking
        if self.evaluator_config.metrics_config.tracking_config is not None:
            scene_metrics_score.evaluate_tracking(aggregated_object_results_dict, aggregated_num_gt)

        # Prediction
        if self.evaluator_config.metrics_config.prediction_config is not None:
            scene_metrics_score.evaluate_prediction(aggregated_object_results_dict, aggregated_num_gt)

        return scene_metrics_score
