#!/bin/bash
# Starts the two served processes: the FastAPI backend and the Next.js frontend.
# The Streamlit dashboard was removed in the P2b cutover; the frontend lives in web/.

set -euo pipefail

echo "Starting FastAPI backend on port 8000..."
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 &

API_PID=$!

PORT=${PORT:-3000}
echo "Starting the clinician frontend on port $PORT..."
cd web
PRRP_API_URL=${PRRP_API_URL:-http://127.0.0.1:8000} npm run start -- --port "$PORT" &
WEB_PID=$!

# If either process dies, stop the other so the container exits instead of
# serving half a stack.
trap 'kill "$API_PID" "$WEB_PID" 2>/dev/null || true' INT TERM
wait -n "$API_PID" "$WEB_PID"
