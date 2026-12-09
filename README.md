# VéloPrévu

Prévision de la demande horaire BIXI par station à Montréal, de la donnée brute au modèle
surveillé en production. Projet intégrateur « Mise en production et déploiement de solutions IA (MLOps) ».

**Problème métier.** Des stations BIXI se retrouvent vides ou pleines. Prévoir le nombre de départs
de l'heure à venir, station par station, permet d'anticiper le rééquilibrage des vélos.

| Exigence | Réalisation |
|---|---|
| Extraction | `src/ingestion` : historique BIXI, météo Open-Meteo, GBFS ; nouvelles tentatives, manifeste SHA-256 |
| Préparation | `src/preprocessing`, `src/features` : agrégation horaire, validation Pandera, découpage chronologique |
| Modèles | Base saisonnière naïve, Ridge, LightGBM (`src/training`) |
| Suivi | MLflow Tracking + Model Registry (PostgreSQL et stockage local des artefacts), alias `champion` |
| Versionnage | Git, DVC (`dvc.yaml`), configuration dans `configs/` |
| Tests | Pytest, couverture minimale de 80 % imposée |
| CI/CD et sécurité | GitHub Actions : Ruff, tests Windows/Linux, analyses de sécurité, image Docker et déploiement |
| Service | FastAPI (`src/serving`), validation des entrées, clé d'API, version du modèle |
| Observabilité | Journaux JSON, Prometheus, Grafana, Loki |
| Dérive | PSI + Kolmogorov-Smirnov, rapport Evidently, 4 scénarios simulés (`src/monitoring`) |
| Bonus | Réentraînement automatique, rollback, authentification, agent de surveillance avec validation humaine |

## 1. Prérequis

- Python 3.12 ou plus récent
- Git
- Docker Desktop (ou Docker Engine + Compose v2) pour la pile complète
- Facultatif : [Ollama](https://ollama.com) pour l'agent

## 2. Installation

```bash
git clone <url-du-depot> veloprevu && cd veloprevu
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # puis remplacer toutes les valeurs
```

## 3. Premier essai sans réseau ni Docker (5 minutes)

```bash
python -m src.pipeline --source echantillon      # données synthétiques au format des sources réelles
uvicorn src.serving.api:creer_app --factory --port 8000
```

Ouvrir http://localhost:8000/docs et essayer `POST /predict`.

## 4. Données réelles

1. Ouvrir https://bixi.com/fr/donnees-ouvertes/ et copier le lien du fichier de l'année voulue.
2. Le coller dans `configs/config.yaml`, clé `sources.bixi.url_historique`, et ajuster `periode`.
3. Lancer le pipeline complet, en une commande :

```bash
python -m src.pipeline --source reel       # ou : dvc repro
```

Le schéma du CSV BIXI a changé en 2022. Les deux sont acceptés ; si BIXI renomme encore une colonne,
ajouter le nouveau nom dans `sources.bixi.colonnes`.
Les téléchargements HTTPS utilisent le magasin de certificats du système (`truststore`). Si un réseau
d'entreprise intercepte TLS, son certificat racine doit être approuvé dans le magasin de certificats Windows.

| Source | Organisme | Accès | Licence |
|---|---|---|---|
| Historique des déplacements | BIXI Montréal | CSV annuel, bixi.com/fr/donnees-ouvertes | Creative Commons avec attribution (à confirmer sur la page) |
| État des stations | BIXI Montréal | Flux GBFS temps réel | Données ouvertes BIXI |
| Météo horaire | Open-Meteo | API REST sans clé | CC BY 4.0, usage non commercial |

## 5. Pile complète

```bash
docker compose up -d --build
export MLFLOW_TRACKING_URI=http://localhost:5000        # Windows PowerShell : $env:MLFLOW_TRACKING_URI="..."
export VELOPREVU_API_URL=http://localhost:8000
export VELOPREVU_API_KEY=<valeur du .env>
python -m src.pipeline --source reel
curl -X POST http://localhost:8000/admin/reload -H "X-API-Key: $VELOPREVU_API_KEY"
```

La pile comprend PostgreSQL (backend MLflow), MLflow, l'API, Prometheus, Loki avec Promtail et Grafana.
MinIO n'est pas utilisé : le serveur MLflow stocke les artefacts dans le volume Docker `donnees_artefacts`.
Les identifiants MinIO ne sont donc plus nécessaires dans `.env`.
Le conteneur temporaire `mlflow-init` attribue ce volume à l'utilisateur non-root de MLflow
avant son démarrage, y compris si le volume existe déjà.

| Service | Adresse |
|---|---|
| API (documentation interactive) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Grafana (tableau « VéloPrévu : production ») | http://localhost:3000 |
| Prometheus (onglet Alerts) | http://localhost:9090 |
| PostgreSQL | Interne à Docker, port 5432 |
| Loki / Promtail | Internes à Docker, sans interface web exposée |

## 6. Commandes utiles

| Action | Commande |
|---|---|
| Tests et couverture | `pytest` |
| Qualité du code | `ruff check . && ruff format --check .` |
| Envoyer du trafic à l'API | `python scripts/rejouer_trafic.py --scenario aucune --n 300` |
| Simuler une dérive et produire le rapport | `python -m src.monitoring.derive --scenario hiver` |
| Dérive sur le trafic réellement servi | `python -m src.monitoring.derive --journal` |
| Détection puis réentraînement automatique | `python -m src.monitoring.reentrainement --scenario hiver` |
| Versions du modèle | `python -m src.training.registre lister` |
| Rollback | `python -m src.training.registre rollback` puis `POST /admin/reload` |
| Agent de surveillance | `python -m src.llm_agents.agent "Y a-t-il un incident ?"` |
| Valider une proposition de l'agent | `python -m src.llm_agents.valider approuver <id>` |

Scénarios de dérive : `aucune` (contrôle), `hiver` (dérive des données), `capteur` (température bloquée à 0 °C),
`concept` (mêmes entrées, demande divisée par deux).

Les runs candidats MLflow contiennent `ecart_surapprentissage` (MAE validation moins MAE entraînement)
et `ecart_surapprentissage_rmse` (RMSE validation moins RMSE entraînement). Un écart positif peut
indiquer un surapprentissage, mais aussi une différence entre périodes. Les runs finaux ne contiennent
pas ces métriques de validation : ils concernent le modèle réentraîné sur entraînement + validation.

Pour compléter les runs terminés existants à partir de leurs métriques déjà enregistrées, sélectionner
le même registre MLflow que celui utilisé pour l'entraînement, puis prévisualiser et appliquer :

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow-reel-2025.db"  # adapter au registre utilisé
python -m src.training.surapprentissage
python -m src.training.surapprentissage --appliquer
```

Les métriques existantes ne sont pas modifiées. Les runs sans métriques source sont signalés dans
`incomplets` et ne peuvent pas être complétés sans ces données.

### Raccourcis PowerShell pour Windows

À la racine du dépôt, dans PowerShell et avec l’environnement virtuel activé, `.\taches.ps1` remplace
plusieurs commandes Python, Docker et de qualité. Sans argument, ou avec `aide`, le script affiche les
tâches et les options disponibles :

```powershell
.\taches.ps1
.\taches.ps1 aide
```

| Tâche | Description et exemple |
|---|---|
| `installer` | Installe les dépendances de `requirements.txt` avec pip : `.\taches.ps1 installer`. |
| `qualite` | Vérifie le code avec `ruff check .` et contrôle le format sans modifier les fichiers : `.\taches.ps1 qualite`. |
| `format` | Applique les corrections automatiques de Ruff et reformate les fichiers : `.\taches.ps1 format`. |
| `tests` | Lance Pytest : `.\taches.ps1 tests`. |
| `pipeline` | Exécute le pipeline de données et d’entraînement. Par défaut, la source est `reel` ; pour l’échantillon synthétique : `.\taches.ps1 pipeline -Source echantillon`. |
| `api` | Démarre l’API avec Uvicorn sur le port 8000 : `.\taches.ps1 api`. |
| `pile` | Crée les répertoires nécessaires puis démarre/reconstruit la pile Docker : `.\taches.ps1 pile`. |
| `arret` | Arrête la pile avec `docker compose down` : `.\taches.ps1 arret`. |
| `derive` | Simule un scénario de dérive et produit le rapport. Le scénario par défaut est `hiver` : `.\taches.ps1 derive -Scenario capteur`. |
| `reentrainement` | Lance la détection et le réentraînement pour le scénario choisi : `.\taches.ps1 reentrainement -Scenario hiver`. |
| `rollback` | Restaure la version précédente du modèle dans le registre, puis demande à l’API de recharger le modèle. Nécessite la pile en marche et `VELOPREVU_API_KEY` défini : `.\taches.ps1 rollback`. |
| `rejouer` | Envoie du trafic simulé à l’API. Exemple avec le scénario de contrôle : `.\taches.ps1 rejouer -Scenario aucune`. |
| `agent` | Demande à l’agent un état du modèle en production : `.\taches.ps1 agent`. |
| `dashboard` | Régénère le tableau de bord Grafana depuis sa configuration : `.\taches.ps1 dashboard`. |
| `env` | Définit les variables d’environnement MLflow et de l’API à partir de l’URL et de la clé trouvées dans `.env` : `. .\taches.ps1 env`. Le point initial est nécessaire pour conserver les variables dans le terminal courant. |
| `securite` | Installe les outils d’analyse, puis lance Bandit et pip-audit (avec l’exception documentée dans la section précédente) : `.\taches.ps1 securite`. |
| `secrets` | Lance Gitleaks dans Docker pour rechercher des secrets dans les fichiers et l’historique Git : `.\taches.ps1 secrets`. |
| `trivy` | Construit l’image locale de l’API puis analyse ses vulnérabilités critiques et élevées avec Trivy : `.\taches.ps1 trivy`. |
| `sonar` | Lance Pytest puis l’analyse SonarQube locale. Démarrez d’abord `docker compose -f docker-compose.sonar.yml up -d`, créez un jeton SonarQube et définissez `$env:SONAR_TOKEN` : `.\taches.ps1 sonar`. |

Les paramètres sont facultatifs et validés par le script :

| Paramètre | Valeurs acceptées | Valeur par défaut | Utilisé par |
|---|---|---|---|
| `-Source` | `reel`, `echantillon` | `reel` | `pipeline` |
| `-Scenario` | `aucune`, `hiver`, `capteur`, `concept` | `hiver` | `derive`, `reentrainement`, `rejouer` |
| `-Api` | URL | `http://localhost:8000` | `rollback`, `rejouer`, `env` |

Si l’exécution des scripts est bloquée par la stratégie PowerShell du poste, autorisez les scripts locaux pour votre compte :

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 7. GitHub Actions, sécurité et versions

Les workflows de `.github/workflows/` automatisent les contrôles et les publications :

| Workflow | Déclenchement et rôle |
|---|---|
| `ci-cd.yml` | À chaque push sur `main` et Pull Request : Ruff et tests sous Windows et Linux, contrôles de sécurité, construction et test de l'image Docker. Sur `main`, publie l'image dans GHCR. |
| `securite.yml` | Appelé par la CI et les releases, ou lancé chaque lundi : Bandit (code Python), pip-audit (dépendances), Gitleaks (secrets) et Trivy (fichiers et configuration). |
| `codeql.yml` | À chaque push sur `main` et Pull Request, ainsi qu'une fois par semaine : analyse statique Python, résultats dans **Security > Code scanning**. |
| `sonarqube.yml` | Analyse SonarCloud sur `main`, les Pull Requests ou manuellement. Le workflow est ignoré si le secret `SONAR_TOKEN` n'est pas configuré. |
| `release.yml` | À la création et à l'envoi d'un tag `v*.*.*` : contrôles de sécurité, image analysée et publiée dans GHCR, puis GitHub Release avec notes générées. |

Dependabot propose chaque semaine des mises à jour des dépendances Python, Docker et GitHub Actions (`.github/dependabot.yml`).
Les outils locaux Bandit et pip-audit sont isolés dans `requirements-securite.txt` ; ils ne sont pas requis pour exécuter l'API.
Pour exécuter localement les contrôles du code et des dépendances :

```bash
pip install -r requirements-securite.txt
bandit -r src scripts -ll -c pyproject.toml
pip-audit -r requirements.txt --ignore-vuln PYSEC-2026-2447
```

L'exception `PYSEC-2026-2447` concerne une dépendance indirecte de DVC sans correctif disponible ; elle est documentée dans le workflow de sécurité.

Pour créer une release, créer et pousser un tag de version, par exemple `git tag v1.0.0` puis `git push origin v1.0.0`.
L'image est publiée sous `ghcr.io/<propriétaire>/<dépôt>:1.0.0` et `:latest`.

Le déploiement automatique de l'API nécessite un runner Windows auto-hébergé avec Docker Desktop. Dans **Settings > Secrets and variables > Actions**, configurer les variables `DEPLOIEMENT_ACTIF=true` et `DOSSIER_PROJET` (répertoire local contenant `docker-compose.yml` et `.env`), ainsi que le secret `VELOPREVU_API_KEY`. Sans ces prérequis, le job de déploiement est ignoré.

Pour l'analyse SonarCloud, ajouter le secret `SONAR_TOKEN` et désactiver **Automatic Analysis** dans les paramètres du projet SonarCloud. Une instance SonarQube locale peut être démarrée avec `docker compose -f docker-compose.sonar.yml up -d` ; voir les cibles `sonar` et les commentaires dans `Makefile` pour lancer l'analyse.

## 8. Exemple d'appel

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" -H "X-API-Key: $VELOPREVU_API_KEY" \
  -d '{"station": "<nom exact, voir GET /model>", "horodatage": "2025-07-15T17:00:00",
       "temperature": 24.5, "precipitation": 0, "vent": 12,
       "demande_h_1": 9, "demande_h_2": 7, "demande_h_24": 10, "demande_h_168": 11, "moyenne_24h": 4.2}'
```

Réponse : `{"id_prediction": "...", "prediction": 11.01, "version_modele": "1", "unite": "départs par heure"}`

## 9. Déroulé de la démonstration

1. `python -m src.pipeline --source reel` : extraction, préparation, entraînement.
2. MLflow : comparer les runs, montrer la version `champion` dans le registre.
3. `pytest`, puis un `git push` et l'exécution dans l'onglet Actions de GitHub.
4. `/docs` : une prédiction valide, une entrée invalide (422), une station inconnue.
5. `python scripts/rejouer_trafic.py --scenario aucune` : Grafana se remplit.
6. `python scripts/rejouer_trafic.py --scenario hiver` puis `python -m src.monitoring.derive --journal` :
   l'alerte de dérive apparaît dans Grafana et Prometheus ; ouvrir le rapport HTML dans `reports/derive/`.
7. `python -m src.monitoring.reentrainement --journal` : version 2 promue, API rechargée.
8. `python -m src.training.registre rollback` : retour à la version 1.
9. Agent : rapport d'incident, proposition, validation humaine.

## 10. Structure

```
configs/            configuration (aucun secret) et scénarios d'évaluation de l'agent
data/               raw, processed, features (hors Git, suivis par DVC)
notebooks/          exploration et expérimentation
src/
  common/           configuration, journalisation JSON
  ingestion/        extraction et échantillon synthétique
  preprocessing/    nettoyage, agrégation, validation
  features/         variables et découpage temporel
  training/         entraînement, registre, rollback
  evaluation/       métriques et analyse des erreurs
  serving/          API FastAPI
  monitoring/       dérive, simulation, réentraînement
  llm_agents/       agent de surveillance, outils, validation humaine, évaluation
tests/              tests unitaires et d'intégration
monitoring/         Prometheus, alertes, Grafana, Promtail
scripts/            trafic rejoué, test de fumée
.github/
  workflows/       CI/CD, sécurité, CodeQL, SonarCloud, releases
  dependabot.yml   mises à jour automatiques des dépendances et actions
requirements-securite.txt outils locaux d'analyse de sécurité
docker-compose.sonar.yml SonarQube local
```

## 11. Limites connues

- L'API reçoit les retards de demande dans la requête ; elle ne les calcule pas à partir du flux GBFS.
- Après un rollback, le jeu de référence de la dérive reste celui du dernier modèle promu.
- Les scénarios de dérive sont simulés ; un hiver réel de données BIXI les remplacerait avantageusement.
- La sélection des stations les plus actives porte sur toute la période étudiée.
- L'image Docker tourne avec l'utilisateur root ; à durcir pour une vraie production.

## 12. Sources externes et usage de l'IA générative

- Données : BIXI Montréal, Open-Meteo (voir section 4).
- Bibliothèques : voir `requirements.txt`.
- IA générative : <à compléter par l'équipe : ce qui a été généré, relu, modifié>.
