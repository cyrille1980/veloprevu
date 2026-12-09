"""Métriques de surapprentissage et mise à jour des runs existants."""

import math

import pytest
from mlflow import MlflowClient

from src.training.surapprentissage import calculer_ecarts, completer_runs


def test_calculer_ecarts_et_valeurs_manquantes():
    assert calculer_ecarts({"train_mae": 2.0, "val_mae": 3.0, "train_rmse": 5.0, "val_rmse": 4.0}) == {
        "ecart_surapprentissage": 1.0,
        "ecart_surapprentissage_rmse": -1.0,
    }
    assert calculer_ecarts({"train_mae": 2.0, "val_mae": math.nan, "train_rmse": 1.0}) == {}


def test_completer_runs_apercu_application_et_idempotence(tmp_path):
    client = MlflowClient(tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    experiment_id = client.create_experiment("tests")

    def creer_run(metrics, tags=None, status="FINISHED"):
        run = client.create_run(experiment_id, tags=tags)
        for key, value in metrics.items():
            client.log_metric(run.info.run_id, key, value)
        if status != "RUNNING":
            client.set_terminated(run.info.run_id, status)
        return run.info.run_id

    candidat = creer_run(
        {"train_mae": 2.0, "val_mae": 3.0, "train_rmse": 3.0, "val_rmse": 5.0, "ecart_surapprentissage": 42.0}
    )
    ancien = creer_run({"train_mae": 2.0, "val_mae": 1.5})
    final = creer_run({"test_mae": 1.0}, {"etape": "final"})
    actif = creer_run({"train_mae": 1.0, "val_mae": 2.0}, status="RUNNING")

    apercu = completer_runs(client, "tests")
    assert apercu["examines"] == 3
    assert apercu["runs_a_modifier"] == 2
    assert apercu["metriques_a_ajouter"] == 2
    assert {item["run_id"] for item in apercu["incomplets"]} == {ancien, final}
    assert "ecart_surapprentissage_rmse" not in client.get_run(candidat).data.metrics

    completer_runs(client, "tests", appliquer=True)
    mesures = client.get_run(candidat).data.metrics
    assert mesures["ecart_surapprentissage"] == 42.0
    assert mesures["ecart_surapprentissage_rmse"] == 2.0
    assert client.get_run(ancien).data.metrics["ecart_surapprentissage"] == -0.5
    assert "ecart_surapprentissage" not in client.get_run(actif).data.metrics
    assert completer_runs(client, "tests", appliquer=True)["metriques_a_ajouter"] == 0
    assert len(client.get_metric_history(candidat, "ecart_surapprentissage_rmse")) == 1


def test_experience_inexistante(tmp_path):
    client = MlflowClient(tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    with pytest.raises(ValueError, match="introuvable"):
        completer_runs(client, "absente")
