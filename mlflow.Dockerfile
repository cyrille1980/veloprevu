# Serveur MLflow avec le pilote PostgreSQL (backend store) ; les artefacts sont stockés dans un volume local
FROM python:3.12-slim
RUN pip install --no-cache-dir mlflow==3.18.0 psycopg2-binary
RUN useradd --system --uid 10001 --create-home appuser
USER appuser
EXPOSE 5000
