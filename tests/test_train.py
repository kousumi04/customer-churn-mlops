"""Tests for model-training configuration."""

from src.models.train import configure_mlflow


def test_configure_mlflow_uses_config_for_empty_environment_overrides(
    monkeypatch,
) -> None:
    """Empty workflow secrets should not override the configured tracking backend."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "")
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "")
    configured_values = {}

    monkeypatch.setattr(
        "src.models.train.mlflow.set_tracking_uri",
        lambda value: configured_values.update(tracking_uri=value),
    )
    monkeypatch.setattr(
        "src.models.train.mlflow.set_registry_uri",
        lambda value: configured_values.update(registry_uri=value),
    )
    monkeypatch.setattr(
        "src.models.train.mlflow.set_experiment",
        lambda value: configured_values.update(experiment_name=value),
    )

    configure_mlflow(
        {
            "mlflow": {
                "tracking_uri": "sqlite:///mlflow.db",
                "experiment_name": "configured-experiment",
            }
        }
    )

    assert configured_values == {
        "tracking_uri": "sqlite:///mlflow.db",
        "registry_uri": "sqlite:///mlflow.db",
        "experiment_name": "configured-experiment",
    }
