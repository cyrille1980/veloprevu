# Image de l'API VéloPrévu
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

# libgomp1 : requis par LightGBM ; curl : sonde de santé
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Les dépendances d'abord : cette couche reste en cache tant que requirements.txt ne change pas.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY configs ./configs
COPY scripts ./scripts

# Utilisateur sans privilèges : l'API n'a pas besoin d'être root (bonne pratique, exigée par Trivy).
# Les dossiers de travail lui appartiennent ; les volumes de docker-compose s'y montent.
RUN useradd --system --uid 10001 --create-home appuser \
    && mkdir -p logs reports models data/features \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.serving.api:creer_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
