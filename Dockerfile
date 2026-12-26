FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/artifacts

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model.py train.py evaluate.py app.py Titanic-Dataset.csv ./

# Train and evaluate the model during image build so the API starts ready to serve
RUN python train.py --data Titanic-Dataset.csv --model-dir /app/artifacts && \
    python evaluate.py --model-dir /app/artifacts

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
