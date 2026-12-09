"""Métriques d'écart entre validation et entraînement pour les candidats MLflow."""

import argparse
import json
import math
from collections.abc import Mapping

from mlflow import MlflowClient

from src.common.config import charger_config, uri_mlflow

ECARTS = {
    "ecart_surapprentissage": ("train_mae", "val_mae"),
    "ecart_surapprentissage_rmse": ("train_rmse", "val_rmse"),
}


def calculer_ecarts(metriques: Mapping[str, float]) -> dict[str, float]:
    """Calcule les écarts disponibles, sans inventer de métriques manquantes."""
    resultat = {}
    for nom, (train, validation) in ECARTS.items():
        if train in metriques and validation in metriques:
            ecart = metriques[validation] - metriques[train]
            if math.isfinite(ecart):
                resultat[nom] = ecart
    return resultat


def completer_runs(client: MlflowClient, experience: str, appliquer: bool = False) -> dict:
    """Complète uniquement les écarts absents des runs terminés de l'expérience."""
    experiment = client.get_experiment_by_name(experience)
    if experiment is None:
        raise ValueError(f"Expérience MLflow introuvable : {experience}")

    bilan = {"examines": 0, "runs_a_modifier": 0, "metriques_a_ajouter": 0, "incomplets": []}
    page_token = None
    while True:
        page = client.search_runs(
            [experiment.experiment_id], filter_string="attributes.status = 'FINISHED'", page_token=page_token
        )
        for run in page:
            bilan["examines"] += 1
            metriques = run.data.metrics
            ecarts = calculer_ecarts(metriques)
            manquants = {nom: valeur for nom, valeur in ecarts.items() if nom not in metriques}
            if manquants:
                bilan["runs_a_modifier"] += 1
                bilan["metriques_a_ajouter"] += len(manquants)
                if appliquer:
                    for nom, valeur in manquants.items():
                        client.log_metric(run.info.run_id, nom, valeur)
            absents = [nom for nom in ECARTS if nom not in ecarts and nom not in metriques]
            if absents:
                bilan["incomplets"].append({"run_id": run.info.run_id, "ecarts_indisponibles": absents})
        page_token = page.token
        if not page_token:
            break
    return bilan


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description="Complète les écarts de surapprentissage des runs MLflow.")
    analyseur.add_argument("--appliquer", action="store_true", help="écrit les métriques absentes (sinon aperçu)")
    args = analyseur.parse_args()
    cfg = charger_config()
    uri = uri_mlflow(cfg)
    print(f"Registre MLflow : {uri}")
    print(
        json.dumps(
            completer_runs(MlflowClient(tracking_uri=uri), cfg["mlflow"]["experience"], args.appliquer), indent=2
        )
    )
