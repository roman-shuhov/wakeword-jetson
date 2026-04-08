#!/bin/bash
# =============================================================================
# 05_deploy.sh
# Deploys trained wake word model to Home Assistant NUC
# =============================================================================

set -e

WAKE_WORD="ey_kuzya"
NUC_USER="t3rm1t"
NUC_IP=""
MODEL_DIR="$HOME/openwakeword-training/output"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --wake-word) WAKE_WORD="$2"; shift 2 ;;
        --nuc-ip) NUC_IP="$2"; shift 2 ;;
        --nuc-user) NUC_USER="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ -z "$NUC_IP" ]; then
    echo "ERROR: --nuc-ip is required"
    echo "Usage: bash scripts/05_deploy.sh --nuc-ip 192.168.1.100 --wake-word ey_kuzya"
    exit 1
fi

MODEL_FILE="$MODEL_DIR/${WAKE_WORD}.onnx"

if [ ! -f "$MODEL_FILE" ]; then
    echo "ERROR: Model not found: $MODEL_FILE"
    echo "Run: bash scripts/04_train.sh --wake-word $WAKE_WORD"
    exit 1
fi

echo "============================================"
echo " Deploying Wake Word Model"
echo " Wake word: $WAKE_WORD"
echo " NUC: $NUC_USER@$NUC_IP"
echo "============================================"

# Copy model to NUC
echo "[1/3] Copying model to NUC..."
ssh "$NUC_USER@$NUC_IP" "mkdir -p ~/docker/openwakeword/models"
scp "$MODEL_FILE" "$NUC_USER@$NUC_IP:~/docker/openwakeword/models/"
echo "  Model copied."

# Restart openWakeWord container on NUC
echo "[2/3] Restarting openWakeWord on NUC..."
ssh "$NUC_USER@$NUC_IP" "cd ~/docker && docker compose restart openwakeword"
sleep 5
echo "  Container restarted."

# Verify model is loaded
echo "[3/3] Verifying deployment..."
LOGS=$(ssh "$NUC_USER@$NUC_IP" "docker logs openwakeword 2>&1 | tail -20")
echo "$LOGS"

if echo "$LOGS" | grep -qi "error\|failed"; then
    echo ""
    echo "WARNING: Possible errors in logs above. Check manually."
else
    echo ""
    echo "============================================"
    echo " Deployment Complete!"
    echo "============================================"
fi

echo ""
echo "Next steps in Home Assistant:"
echo "  1. Settings → Voice Assistants → Edit your assistant"
echo "  2. Wake Word → openWakeWord"
echo "  3. Select: $WAKE_WORD"
echo "  4. Click Update"
echo ""
echo "Then say '$WAKE_WORD' to test!"
