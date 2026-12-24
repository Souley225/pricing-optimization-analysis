#!/bin/bash
uvicorn pricing.api:app --host 127.0.0.1 --port 8000 &

# L'interface attend elle-même que l'API réponde.
exec streamlit run pricing/app.py \
    --server.port=7860 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false
