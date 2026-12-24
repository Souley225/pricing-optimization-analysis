# Hugging Face Space : l'API et l'interface tournent dans le même conteneur.
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["bash", "start.sh"]
