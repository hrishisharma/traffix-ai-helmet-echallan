#!/usr/bin/env bash
# ==============================================================================
# TRAFFIX AI: Autonomous Helmet Violation & E-Challan Enforcement System
# Launch Script
# ==============================================================================

set -e

# Resolve script directory
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
cd "$DIR"

# Select Python environment
VENV_PATH="/home/hrishi/BDS_Core/.venv"
if [ -d "$DIR/.venv" ]; then
    VENV_PATH="$DIR/.venv"
fi

if [ -f "$VENV_PATH/bin/activate" ]; then
    # shellcheck source=/dev/null
    source "$VENV_PATH/bin/activate"
    STREAMLIT_CMD="$VENV_PATH/bin/streamlit"
else
    STREAMLIT_CMD="streamlit"
fi

# Configure port (default: 8503, override via argument or $PORT)
PORT="${1:-${PORT:-8503}}"
# Strip leading --port= or --port if passed
if [[ "$PORT" == --port* ]]; then
    PORT="${PORT#*=}"
    PORT="${PORT#--port }"
fi

echo "======================================================================"
echo "🚦 Starting TRAFFIX AI Helmet & E-Challan Enforcement System"
echo "📂 Project Dir : $DIR"
echo "🐍 Environment : $VENV_PATH"
echo "🌐 Port        : $PORT"
echo "🔗 Access URL  : http://localhost:$PORT"
echo "======================================================================"

exec "$STREAMLIT_CMD" run "$DIR/app.py" --server.port "$PORT" --server.headless false "$@"
