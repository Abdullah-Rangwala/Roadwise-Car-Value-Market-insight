FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1

# Install only what serving needs (smaller, faster image than the full requirements.txt)
RUN pip install --no-cache-dir pandas numpy scikit-learn xgboost lightgbm \
    fastapi "uvicorn[standard]" joblib scipy

COPY src ./src
COPY models ./models

EXPOSE 8000
CMD ["uvicorn", "carprice.api:app", "--host", "0.0.0.0", "--port", "8000"]
