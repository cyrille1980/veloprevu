# Raccourcis VéloPrévu pour Windows (équivalent du Makefile).
# Usage, dans PowerShell avec l'environnement virtuel activé :
#     .\taches.ps1 tests
#     .\taches.ps1 pipeline -Source echantillon
#     .\taches.ps1 derive -Scenario hiver
# Si PowerShell refuse d'exécuter le script :
#     Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
param(
    [Parameter(Position = 0)]
    [ValidateSet("aide", "installer", "qualite", "format", "tests", "pipeline", "api", "pile", "arret",
                 "derive", "reentrainement", "rollback", "rejouer", "agent", "dashboard", "env",
                 "securite", "secrets", "trivy", "sonar")]
    [string]$Tache = "aide",
    [ValidateSet("reel", "echantillon")]
    [string]$Source = "reel",
    [ValidateSet("aucune", "hiver", "capteur", "concept")]
    [string]$Scenario = "hiver",
    [string]$Api = "http://localhost:8000"
)

$env:PYTHONUTF8 = "1"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"

# Arrête le script si la dernière commande externe a échoué.
function Verifier { if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }

switch ($Tache) {
    "installer"      { pip install -r requirements.txt }
    "qualite"        { ruff check .; Verifier; ruff format --check . }
    "format"         { ruff check --fix .; ruff format . }
    "tests"          { pytest }
    "pipeline"       { python -m src.pipeline --source $Source }
    "api"            { uvicorn src.serving.api:creer_app --factory --port 8000 }
    "pile" {
        # Dossiers partagés avec les conteneurs, puis pile complète.
        foreach ($d in "logs", "reports", "models", "data\features") { New-Item -ItemType Directory -Force $d | Out-Null }
        docker compose up -d --build
    }
    "arret"          { docker compose down }
    "derive"         { python -m src.monitoring.derive --scenario $Scenario }
    "reentrainement" { python -m src.monitoring.reentrainement --scenario $Scenario }
    "rollback" {
        python -m src.training.registre rollback; Verifier
        Invoke-RestMethod -Method Post -Uri "$Api/admin/reload" -Headers @{ "X-API-Key" = $env:VELOPREVU_API_KEY }
    }
    "rejouer"        { python scripts/rejouer_trafic.py --scenario $Scenario --url $Api }
    "agent"          { python -m src.llm_agents.agent "Fais le point sur l'état du modèle en production." }
    "dashboard"      { python monitoring/generer_dashboard.py }
    "securite" {
        # Sécurité du code (Bandit) et des dépendances (pip-audit), comme dans la CI.
        pip install -q -r requirements-securite.txt; Verifier
        bandit -r src scripts -ll -c pyproject.toml; Verifier
        # PYSEC-2026-2447 : diskcache, dépendance indirecte de DVC, sans correctif (voir securite.yml).
        pip-audit -r requirements.txt --ignore-vuln PYSEC-2026-2447
    }
    "secrets" {
        # Gitleaks (via Docker) : cherche des secrets dans les fichiers et l'historique Git.
        docker run --rm -v "${PWD}:/repo" zricethezav/gitleaks:latest detect --source /repo --config /repo/.gitleaks.toml --verbose
    }
    "trivy" {
        # Trivy (via Docker, version épinglée) : vulnérabilités de l'image de l'API.
        docker build -t veloprevu-api:local .; Verifier
        docker run --rm -v /var/run/docker.sock:/var/run/docker.sock aquasec/trivy:0.69.3 image --severity CRITICAL,HIGH --ignore-unfixed veloprevu-api:local
    }
    "sonar" {
        # Analyse SonarQube locale : démarrer d'abord le serveur (docker compose -f docker-compose.sonar.yml up -d),
        # créer un jeton sur http://localhost:9000 puis : $env:SONAR_TOKEN = "le_jeton"
        if (-not $env:SONAR_TOKEN) { Write-Error "Définir d'abord SONAR_TOKEN (jeton créé dans SonarQube)."; exit 1 }
        pytest; Verifier
        docker run --rm -e SONAR_HOST_URL="http://host.docker.internal:9000" -e SONAR_TOKEN="$env:SONAR_TOKEN" -v "${PWD}:/usr/src" sonarsource/sonar-scanner-cli
    }
    "env" {
        # Variables du poste pour parler à la pile Docker : à lancer avec un point devant,
        #     . .\taches.ps1 env
        # pour qu'elles restent définies dans le terminal. La clé d'API est lue dans .env.
        $env:MLFLOW_TRACKING_URI = "http://localhost:5000"
        $env:VELOPREVU_API_URL = $Api
        $ligne = Get-Content .env -ErrorAction SilentlyContinue | Where-Object { $_ -match "^VELOPREVU_API_KEY=" }
        if ($ligne) { $env:VELOPREVU_API_KEY = ($ligne -split "=", 2)[1] }
        Write-Host "MLFLOW_TRACKING_URI, VELOPREVU_API_URL et VELOPREVU_API_KEY sont définies."
    }
    default {
        Write-Host "Tâches : installer, qualite, format, tests, pipeline, api, pile, arret, derive,"
        Write-Host "         reentrainement, rollback, rejouer, agent, dashboard, env"
        Write-Host "Options : -Source reel|echantillon   -Scenario aucune|hiver|capteur|concept   -Api <url>"
    }
}
