# Serveur MLflow avec les pilotes PostgreSQL (backend store) et S3/MinIO (artifact store)
FROM python:3.12-slim
RUN pip install --no-cache-dir mlflow==3.18.0 psycopg2-binary boto3
RUN useradd --system --uid 10001 --create-home appuser
USER appuser
EXPOSE 5000
