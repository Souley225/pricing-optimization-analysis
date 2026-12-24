# Hugging Face Space : l'API et l'interface tournent dans le même conteneur.
FROM python:3.11-slim

WORKDIR /app

# libgomp1 est requis par LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/
COPY start.sh ./

ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["bash", "start.sh"]
