#!/bin/bash
set -e
cd /workspaces/PC-Free/ibm-opencode-gateway
source .venv/bin/activate

export IBM_WXO_URL="https://api.ap-south-1.dl.watson-orchestrate.ibm.com/instances/20260811-0650-2202-1043-6bd26d038627"
export IBM_WXO_MODEL="bedrock/us.anthropic.claude-sonnet-4-6"

test -n "$IBM_API_KEY"     || { echo "IBM_API_KEY missing"; exit 1; }
test -n "$GATEWAY_API_KEY" || { echo "GATEWAY_API_KEY missing"; exit 1; }

echo "Starting IBM OpenCode gateway on http://127.0.0.1:8001"
uvicorn ibm_gateway:app --host 127.0.0.1 --port 8001
