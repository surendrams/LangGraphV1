#!/bin/bash

# -------- CONFIG --------
VENV_PY="/Users/surendra/Documents/Learning/Practice/LangGraphV1/.venv/bin/python"
APP_MODULE="app:app"   # <-- CHANGE THIS if your FastAPI app file is different
# ------------------------

echo "Using Python: $VENV_PY"
echo "Installing required packages..."

# 1. Upgrade pip and wheel
$VENV_PY -m pip install --upgrade pip setuptools wheel

# 2. Install Google GenAI + LangChain adapters + FastAPI + uvicorn
$VENV_PY -m pip install --upgrade \
    langchain-google-genai \
    google-generativeai \
    google-genai \
    fastapi \
    uvicorn \
    python-dotenv

# 3. Remove conflicting top-level google package if installed
if $VENV_PY -m pip show google > /dev/null 2>&1; then
    echo "Removing conflicting 'google' package..."
    $VENV_PY -m pip uninstall -y google
else
    echo "'google' package not present — OK"
fi

# 4. Run import diagnostic
echo "Running import diagnostics..."
$VENV_PY - <<'PY'
import importlib, traceback, sys

print("Python Executable:", sys.executable)
modules = [
    "langchain_google_genai",
    "google.genai",
    "google.generativeai",
    "google.ai",
]

for m in modules:
    print("="*50)
    print("Trying:", m)
    try:
        importlib.import_module(m)
        print("SUCCESS:", m)
    except Exception as e:
        print("FAILED:", m)
        traceback.print_exc(limit=2)
PY

echo ""
echo "-------------------------------------------"
echo " Google Cloud Authentication Setup"
echo "-------------------------------------------"

# 5. Ask user for Service Account JSON
read -p "Enter FULL PATH to service-account.json: " SA_PATH
read -p "Enter your Google Cloud Project ID: " PROJECT_ID

if [ ! -f "$SA_PATH" ]; then
    echo "ERROR: File not found: $SA_PATH"
    exit 1
fi

# 6. Export variables for this session
export GOOGLE_APPLICATION_CREDENTIALS="$SA_PATH"
export GOOGLE_CLOUD_PROJECT="$PROJECT_ID"

echo "Environment variables set:"
echo "  GOOGLE_APPLICATION_CREDENTIALS=$GOOGLE_APPLICATION_CREDENTIALS"
echo "  GOOGLE_CLOUD_PROJECT=$GOOGLE_CLOUD_PROJECT"

echo ""
echo "-------------------------------------------"
echo " Starting Uvicorn Server..."
echo "-------------------------------------------"

# 7. Start uvicorn using venv python
$VENV_PY -m uvicorn $APP_MODULE --reload

