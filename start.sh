#!/bin/bash
# Start the Project RAG Chat app
# On first run, downloads the embedding model (~90MB, one-time)
cd "$(dirname "$0")"
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
