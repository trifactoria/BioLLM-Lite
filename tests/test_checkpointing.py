from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from biollm.checkpointing import (
    BIOMLP_STATE,
    read_checkpoint_config,
    save_baseline_checkpoint,
    save_biomlp_checkpoint,
)
from experiments.tiny_finetune import TinyFinetuneConfig, build_checkpoint_metadata


class FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 2)

    def save_pretrained(self, output_dir: str | Path) -> None:
        Path(output_dir, "fake_model.txt").write_text("model", encoding="utf-8")


class FakeTokenizer:
    def save_pretrained(self, output_dir: str | Path) -> None:
        Path(output_dir, "fake_tokenizer.txt").write_text("tokenizer", encoding="utf-8")


def test_build_checkpoint_metadata_includes_patch_and_eval_fields() -> None:
    config = TinyFinetuneConfig(
        model="test/model",
        patch=True,
        patch_layers=(0,),
        mode="pre_down_proj",
        max_steps=5,
    )
    metrics = {
        "initial_eval_loss": 3.0,
        "final_eval_loss": 2.5,
        "eval_loss_delta": -0.5,
        "eval_loss_percent_change": -16.6,
    }

    metadata = build_checkpoint_metadata(config=config, metrics=metrics)

    assert metadata["base_model"] == "test/model"
    assert metadata["patch_mode"] == "pre_down_proj"
    assert metadata["patch_layers"] == [0]
    assert metadata["training_steps"] == 5
    assert metadata["eval_metrics"]["eval_loss_delta"] == -0.5


def test_save_baseline_checkpoint_writes_config(tmp_path) -> None:
    output_dir = save_baseline_checkpoint(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        output_dir=tmp_path / "baseline",
        metadata={"base_model": "test/model"},
    )

    config = read_checkpoint_config(output_dir)
    assert config["checkpoint_type"] == "baseline_hf"
    assert config["base_model"] == "test/model"
    assert (output_dir / "fake_model.txt").exists()
    assert (output_dir / "fake_tokenizer.txt").exists()


def test_save_biomlp_checkpoint_writes_state_dict_and_config(tmp_path) -> None:
    output_dir = save_biomlp_checkpoint(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        output_dir=tmp_path / "biomlp",
        metadata={
            "base_model": "test/model",
            "patch_mode": "pre_down_proj",
            "patch_layers": [0],
            "lambda_value": -0.05,
            "p": 10.0,
            "num_iterations": 5,
        },
    )

    config = read_checkpoint_config(output_dir)
    assert config["checkpoint_type"] == "biomlp_runtime_state_dict"
    assert config["state_dict_file"] == BIOMLP_STATE
    assert config["patch_layers"] == [0]
    assert (output_dir / BIOMLP_STATE).exists()
    assert (output_dir / "fake_tokenizer.txt").exists()
