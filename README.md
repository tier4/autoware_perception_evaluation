# autoware_perception_evaluation

**perception_eval** is a tool to evaluate perception tasks.

## Documents

[English](docs/en/README.md) | [日本語](docs/ja/README.md)

## Overview

### Evaluate Perception & Sensing task

#### 3D tasks

| Task       |     Metrics      | Sub-metrics                         |
| :--------- | :--------------: | :---------------------------------- |
| Detection  |       mAP        | AP, APH                             |
| Tracking   |      CLEAR       | MOTA, MOTP, IDswitch                |
| Prediction |       WIP        | WIP                                 |
| Sensing    | Check Pointcloud | Detection Area & Non-detection Area |

#### 2D tasks

| Task             | Metrics  | Sub-metrics                          |
| :--------------- | :------: | :----------------------------------- |
| Detection2D      |   mAP    | AP                                   |
| Tracking2D       |  CLEAR   | MOTA, MOTP, IDswitch                 |
| Classification2D | Accuracy | Accuracy, Precision, Recall, F1score |

### Dataset format

We support `T4Dataset` format. This has same structure with [NuScenes](https://www.nuscenes.org/nuscenes).
The expected dataset directory tree is shown as below.

```shell
data_root/
    │── annotation/     ... annotation information in json format.
    │   │── sample.json
    │   │── sample_data.json
    │   │── sample_annotation.json
    │   └── ...
    └── data/           ... raw data.
        │── LIDAR_CONCAT/  # LIDAR_TOP is also OK.
        └── CAM_**/
```

## Using `perception_eval`

### Evaluate with ROS

`perception_eval` is mainly used in [tier4/driving_log_replayer_v2](https://github.com/tier4/driving_log_replayer_v2) that is a tool to evaluate output of [autoware](https://github.com/autowarefoundation/autoware).
If you want to evaluate your perception results through ROS, use `driving_log_replayer` or refer [test/perception_lsim.py](./perception_eval/test/perception_lsim.py).

### Evaluate with your ML model

This is a simple example to evaluate your 3D detection ML model.
Basically, most parts of the codes are same with [test/perception_lsim.py](perception_eval/test/perception_lsim.py), so please refer it.

```python
from perception_eval.config import PerceptionEvaluationConfig
from perception_eval.manager import PerceptionEvaluationManager
from perception_eval.common.object import DynamicObject
from perception_eval.evaluation.result.perception_frame_config import CriticalObjectFilterConfig
from perception_eval.evaluation.result.perception_frame_config import PerceptionPassFailConfig

# REQUIRED:
#   dataset_path: str
#   model: Your 3D ML model

evaluation_config = PerceptionEvaluationConfig(
    dataset_paths=[dataset_path],
    frame_id="base_link",
    result_root_directory="./data/result",
    evaluation_config_dict={"evaluation_task": "detection",...},
    load_raw_data=True,
)

# initialize Evaluation Manager
evaluator = PerceptionEvaluationManager(evaluation_config=evaluation_config)

critical_object_filter_config = CriticalObjectFilterConfig(...)
pass_fail_config = PerceptionPassFailConfig(...)

for frame in datasets:
    unix_time = frame.unix_time
    pointcloud: numpy.ndarray = frame.raw_data["lidar"]
    outputs = model(pointcloud)
    # create a list of estimated objects with your model's outputs
    estimated_objects = [DynamicObject(unix_time=unix_time, ...) for out in outputs]
    # add frame result
    evaluator.add_frame_result(
        unix_time=unix_time,
        ground_truth_now_frame=frame,
        estimated_objects=estimated_objects,
        critical_object_filter_config=critical_object_filter_config,
        frame_pass_fail_config=pass_fail_config,
    )

scene_score = evaluator.get_scene_result()
```

## (For Developer) Release Process

### Release steps

Direct push to `develop` and `main` is not allowed, so the release is done through pull requests.
Only the signed tag is created locally by a maintainer.

1. Create a release branch from `develop`, update the files, and push it.

   ```shell
   VERSION=v<x.y.z>   # e.g. v1.4.2 (tag and PR titles use the "v" prefix)
   git checkout develop
   git pull origin develop
   git checkout -b chore/${VERSION}
   # edit the version (without the "v", i.e. ${VERSION#v}) in perception_eval/package.xml, pyproject.toml and setup.cfg
   git commit -s -am "chore: bump ${VERSION}"
   git push origin chore/${VERSION}
   ```

2. Create a pull request to `develop` and merge it.

   ```shell
   gh pr create --base develop --head "chore/${VERSION}" --title "chore: bump ${VERSION}" --body ""
   ```

3. Create a pull request from `develop` to `main`, and merge it with a **merge commit** (do not squash or rebase).
   The documentation is deployed by merging to `main`.

   ```shell
   gh pr create --base main --head develop --title "chore: sync main with develop (${VERSION})" --body ""
   ```

4. Create and push the signed tag with the script.
   It tags the develop commit merged into `origin/main` (the second parent of the merge commit), not the merge commit, so that the tag is reachable from `develop`.
   It also checks that `perception_eval/package.xml`, `pyproject.toml` and `setup.cfg` have the requested version.

   ```shell
   scripts/tag_release.sh ${VERSION}
   ```

5. Publish the GitHub release.
   [Release Drafter](.github/workflows/release-drafter.yaml) keeps a draft release up to date with the merged pull requests.
   Once the tag is pushed, open the [Releases page](https://github.com/tier4/autoware_perception_evaluation/releases) and edit the draft release:

   - Select the tag `${VERSION}` and set the release title to `${VERSION}`.
   - Review the generated release notes and fix them if necessary.
   - Click **Publish release**.

## (For Developer) Workflow Dependency Lockfile

GitHub Actions dependencies are locked in `.github/workflows/actions.lock` (see [Workflow dependency lockfiles](https://docs.github.com/en/actions/concepts/security/workflow-dependency-lockfiles), public preview).
The lockfile records the commit SHA of every action used in `.github/workflows/`, including actions that are called inside other actions.
Do not edit the lockfile by hand. It is generated by the GitHub CLI extension `gh actions-lock`.

Refer to [this page](https://docs.github.com/en/actions/how-tos/secure-your-work/lock-workflow-dependencies) for details.

### Install

```shell
gh extension install github/gh-actions-lock
# upgrade the extension
gh extension upgrade gh-actions-lock
```

### Update the lockfile

Run the command from the repository root after you add, remove or change an action in `.github/workflows/`.

```shell
# lock all workflows
gh actions-lock
# lock a single workflow
gh actions-lock .github/workflows/pre-commit.yaml
```

The command also rewrites `uses:` references to the resolved version (e.g. `actions/checkout@v5` to `actions/checkout@v5.1.0`).
Review the whole diff and commit the workflow files together with `actions.lock`.

If a tag has moved to another commit, check the history of the upstream repository first. If the move is legitimate, relock it.

```shell
gh actions-lock --relock
```
