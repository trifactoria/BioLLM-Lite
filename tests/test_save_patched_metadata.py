from __future__ import annotations

import json

from experiments.save_patched_metadata import (
    build_experiment_config,
    save_experiment_config,
)


def test_save_experiment_config_writes_expected_metadata(tmp_path) -> None:
    config = build_experiment_config(
        model_name="test/model",
        patch_layers=(0,),
        patch_mode="pre_down_proj",
        lambda_value=-0.05,
        p=10.0,
        num_iterations=5,
        timestamp="20260102T030405Z",
    )

    config_path = save_experiment_config(config, output_root=tmp_path)

    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert config_path.name == "experiment_config.json"
    assert saved["model_name"] == "test/model"
    assert saved["patch_layers"] == [0]
    assert saved["patch_mode"] == "pre_down_proj"
    assert saved["lambda_value"] == -0.05
    assert saved["p"] == 10.0
    assert saved["num_iterations"] == 5
    assert saved["timestamp"] == "20260102T030405Z"
