FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY data data
COPY churn churn
RUN python -m churn.train && useradd app && chown -R app /app
USER app
EXPOSE 8000
CMD ["sh", "-c", "uvicorn churn.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
