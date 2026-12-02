# Raccourcis VéloPrévu. Sous Windows sans make, les commandes équivalentes sont dans le README.
SOURCE ?= reel
SCENARIO ?= hiver
API ?= http://localhost:8000

.PHONY: installer qualite format tests pipeline api pile arret derive reentrainement rollback rejouer agent dashboard securite secrets trivy sonar

installer:
	pip install -r requirements.txt

qualite:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

tests:
	pytest

pipeline:          ## de la donnée brute au modèle enregistré, en une commande
	python -m src.pipeline --source $(SOURCE)

api:               ## API seule, sans Docker
	uvicorn src.serving.api:creer_app --factory --port 8000

pile:              ## pile complète (MLflow, API, Prometheus, Grafana, Loki)
	docker compose up -d --build

arret:
	docker compose down

derive:            ## simulation contrôlée + rapport de dérive
	python -m src.monitoring.derive --scenario $(SCENARIO)

reentrainement:    ## détection puis réentraînement automatique si la performance est dégradée
	python -m src.monitoring.reentrainement --scenario $(SCENARIO)

rollback:          ## retour à la version précédente du modèle
	python -m src.training.registre rollback
	curl -fsS -X POST $(API)/admin/reload -H "X-API-Key: $$VELOPREVU_API_KEY"

rejouer:           ## envoie du trafic à l'API (alimente Grafana)
	python scripts/rejouer_trafic.py --scenario $(SCENARIO) --url $(API)

agent:
	python -m src.llm_agents.agent "Fais le point sur l'état du modèle en production."

dashboard:
	python monitoring/generer_dashboard.py

securite:          ## Bandit (code) et pip-audit (dépendances), comme dans la CI
	pip install -q -r requirements-securite.txt
	bandit -r src scripts -ll -c pyproject.toml
	pip-audit -r requirements.txt --ignore-vuln PYSEC-2026-2447

secrets:           ## Gitleaks : secrets dans les fichiers et l'historique Git
	docker run --rm -v "$(CURDIR):/repo" zricethezav/gitleaks:latest detect --source /repo --config /repo/.gitleaks.toml --verbose

trivy:             ## Trivy : vulnérabilités de l'image Docker
	docker build -t veloprevu-api:local .
	docker run --rm -v /var/run/docker.sock:/var/run/docker.sock aquasec/trivy:0.69.3 image --severity CRITICAL,HIGH --ignore-unfixed veloprevu-api:local

sonar:             ## SonarQube local (serveur : docker compose -f docker-compose.sonar.yml up -d ; export SONAR_TOKEN=...)
	pytest
	docker run --rm -e SONAR_HOST_URL=http://host.docker.internal:9000 -e SONAR_TOKEN -v "$(CURDIR):/usr/src" sonarsource/sonar-scanner-cli
