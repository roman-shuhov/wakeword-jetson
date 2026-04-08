#!/bin/bash
# =============================================================================
# 02_record_samples.sh
# Records wake word voice samples on macOS
# Requires: sox (brew install sox)
# =============================================================================

WAKE_WORD="ey_kuzya"
SAMPLES=30
OUTPUT_DIR="$HOME/wakeword_samples"
JETSON_USER="t3rm1t"
JETSON_IP=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --wake-word) WAKE_WORD="$2"; shift 2 ;;
        --samples) SAMPLES="$2"; shift 2 ;;
        --jetson-ip) JETSON_IP="$2"; shift 2 ;;
        --jetson-user) JETSON_USER="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Check sox
if ! command -v sox &>/dev/null; then
    echo "sox not found. Install with: brew install sox"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "============================================"
echo " Wake Word Sample Recording"
echo " Wake word: $WAKE_WORD"
echo " Samples to record: $SAMPLES"
echo "============================================"
echo ""
echo "Instructions:"
echo "  - Say '$WAKE_WORD' clearly each time"
echo "  - Wait for the beep before speaking"
echo "  - Vary your tone and speed slightly"
echo "  - Keep recordings to 1-2 seconds"
echo ""
echo "Press Enter to start recording..."
read -r

RECORDED=0
while [ $RECORDED -lt $SAMPLES ]; do
    FILE="$OUTPUT_DIR/sample_$(printf '%02d' $RECORDED).wav"

    echo -n "Recording $((RECORDED+1))/$SAMPLES - Say '$WAKE_WORD' now... "

    # Record 2 seconds of audio
    rec -q -r 16000 -c 1 -b 16 "$FILE" trim 0 2 2>/dev/null

    # Check if file has content
    DURATION=$(soxi -D "$FILE" 2>/dev/null || echo "0")
    if (( $(echo "$DURATION > 0.1" | bc -l) )); then
        echo "OK ✓"
        RECORDED=$((RECORDED+1))
    else
        echo "Too short, retrying..."
        rm -f "$FILE"
    fi

    sleep 0.5
done

echo ""
echo "============================================"
echo " Recorded $RECORDED samples to $OUTPUT_DIR"
echo "============================================"

# Transfer to Jetson if IP provided
if [ -n "$JETSON_IP" ]; then
    echo ""
    echo "Transferring samples to Jetson..."
    ssh "$JETSON_USER@$JETSON_IP" "mkdir -p ~/openwakeword-training/synthetic_samples"
    scp "$OUTPUT_DIR/"*.wav "$JETSON_USER@$JETSON_IP:~/openwakeword-training/synthetic_samples/"
    echo "Transferred to Jetson: ~/openwakeword-training/synthetic_samples/"
    echo ""
    echo "Next step on Jetson:"
    echo "  bash scripts/04_train.sh --wake-word $WAKE_WORD"
else
    echo ""
    echo "To transfer to Jetson:"
    echo "  scp $OUTPUT_DIR/*.wav USER@JETSON_IP:~/openwakeword-training/synthetic_samples/"
fi
