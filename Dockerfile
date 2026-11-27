FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY data_prep.py train.py evaluate.py logger_config.py .env.example ./
CMD ["python", "train.py"]