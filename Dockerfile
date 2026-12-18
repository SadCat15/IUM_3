FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY data_prep.py train.py evaluate.py logger_config.py .env.example ./
CMD ["sh", "-c", "python -u data_prep.py && exec python -u train.py"]
