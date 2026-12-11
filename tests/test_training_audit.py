from __future__ import annotations

from pathlib import Path

import pandas as pd

from fingot.utils import read_json


def test_audit_training_has_real_optimizer_steps_and_early_stop() -> None:
    audit = read_json("artifacts/audit/r3_training/AUDIT.json")
    history = pd.read_csv("artifacts/audit/r3_training/training_history.csv")
    assert audit["optimizer"] == "AdamW"
    assert audit["training_data_days"] == 516
    assert audit["batches_per_epoch"] == 17
    assert audit["epochs_ran"] == len(history)
    assert audit["optimizer_steps"] == 272
    assert audit["best_epoch"] == 1
    assert audit["seed_called_before_model_initialization"] is True
    assert "early_stopping" in audit["stop_reason"]
    assert audit["economic_cost_gradient_in_training"] is False


def test_audit_modules_receive_nonzero_gradients_and_change() -> None:
    gradients = pd.read_csv("artifacts/audit/r3_training/gradient_by_epoch.csv")
    changes = pd.read_csv("artifacts/audit/r3_training/parameter_changes_best.csv")
    required = {
        "rvq_level1_embedding",
        "rvq_level2_embedding",
        "llm_operator_parameters",
        "operator_tokenizer",
        "local_temporal_transformer",
        "global_transformer_other",
        "operator_attention_bias",
        "operator_attention_value",
        "prediction_head",
        "transformer_residual_scale",
    }
    assert required.issubset(set(gradients["group"]))
    assert required.issubset(set(changes["group"]))
    assert (gradients["nonzero_fraction"] > 0).all()
    assert (changes["changed_fraction"] > 0).all()


def test_economic_gradient_reaches_transformer_after_first_update() -> None:
    component = read_json(
        "artifacts/audit/r3_training/component_gradients_best_final.json"
    )
    best = component["best"]["economic_loss"]
    assert best["operator_tokenizer"] > 0
    assert best["local_temporal_transformer"] > 0
    assert best["global_transformer_other"] > 0
    assert best["operator_attention_bias"] > 0
    assert best["operator_attention_value"] > 0
    assert best["prediction_head"] > 0


def test_saved_r3_model_uses_nonzero_transformer_and_is_operator_dominated() -> None:
    diagnostics = read_json(
        "artifacts/audit/r3_training/saved_model_diagnostics.json"
    )
    frozen = read_json("artifacts/r3/final/FROZEN.json")
    influence = diagnostics["transformer_influence"]
    assert frozen["selection_rule"]["transformer_residual_scale"] > 0.02
    assert influence["residual_std"] > 0
    assert influence["mean_spearman_with_operator"] > 0.95
    assert diagnostics["operator_diagnostics"]["saturated_fraction"] < 0.05


def test_training_audit_report_and_model_checkpoints_exist() -> None:
    report = Path("reports/TRAINING_AUDIT_CN.md")
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    assert "之前确实训练过" in text
    assert "没有真实换手成本梯度" in text
    assert Path("artifacts/audit/r3_training/best_model.pt").exists()
    assert Path("artifacts/audit/r3_training/final_model.pt").exists()

