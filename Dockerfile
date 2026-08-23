FROM python:3.11-slim

WORKDIR /app

# System deps needed by lightgbm/xgboost wheels on slim images
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir \
    pandas numpy matplotlib scikit-learn statsmodels xgboost lightgbm \
    pyarrow joblib streamlit plotly

# Only the artifacts the app actually needs at runtime
COPY app/ ./app/
COPY models/final_model.joblib ./models/final_model.joblib
COPY models/deployment_meta.json ./models/deployment_meta.json
COPY models/full_feature_history.parquet ./models/full_feature_history.parquet
COPY models/final_leaderboard.csv ./models/final_leaderboard.csv

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app/app.py", \
            "--server.port=8503", "--server.address=0.0.0.0", \
            "--server.headless=true"]
