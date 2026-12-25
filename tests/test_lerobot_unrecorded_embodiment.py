# Copyright 2026 Enactic, Inc.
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

"""LeRobot export of a dataset that declares an embodiment it never recorded."""

from pathlib import Path
import json
import shutil

import pandas as pd
import pytest

from openarm_dataset import Dataset

DATASET_DIR = Path(__file__).parent / "fixture" / "dataset_0.4.0_qpos"
JOINTS = [f"joint{i}" for i in range(1, 8)] + ["gripper"]
ARM_NAMES = [f"{arm}_{joint}.pos" for arm in ("right", "left") for joint in JOINTS]


@pytest.fixture
def dataset(tmp_path):
    # `equipment.embodiments` declares a lifter that plenty of real datasets
    # never record (see tests/test_validate.py).
    root = tmp_path / "dataset"
    shutil.copytree(DATASET_DIR, root)
    for episode_id in ("0", "3"):
        for type_name in ("obs", "action"):
            shutil.rmtree(root / "episodes" / episode_id / type_name / "lifter")
    return Dataset(root)


@pytest.mark.parametrize("format_", ["lerobot_v2.1", "lerobot_v3.0", "gr00t"])
def test_unrecorded_embodiment_is_left_out(dataset, tmp_path, format_):
    output = tmp_path / "output"
    dataset.write(output, format=format_)

    features = json.loads((output / "meta/info.json").read_text())["features"]
    paths = sorted((output / "data").rglob("*.parquet"))
    data = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    for feature in ("action", "observation.state"):
        assert features[feature]["names"] == ARM_NAMES
        assert features[feature]["shape"] == [16]
        assert {len(row) for row in data[feature]} == {16}
    if format_ == "gr00t":
        modality = json.loads((output / "meta/modality.json").read_text())
        for block in ("state", "action"):
            assert list(modality[block]) == [
                "right_arm",
                "right_gripper",
                "left_arm",
                "left_gripper",
            ]
