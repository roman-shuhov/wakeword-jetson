#!/bin/bash
# =============================================================================
# 03_generate_synthetic.sh
# Generates synthetic voice samples using Piper TTS for wake word training
# =============================================================================

set -e

WAKE_WORD="ey_kuzya"
COUNT=500
VOICE="ru_RU-irina-medium"
CONDA_PYTHON="$HOME/miniforge3/envs/wakeword/bin/python3"
OUTPUT_DIR="$HOME/openwakeword-training/synthetic_samples"
VOICES_DIR="$HOME/piper-voices"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --wake-word) WAKE_WORD="$2"; shift 2 ;;
        --count) COUNT="$2"; shift 2 ;;
        --voice) VOICE="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "============================================"
echo " Generating Synthetic Samples"
echo " Wake word: $WAKE_WORD"
echo " Count: $COUNT"
echo " Voice: $VOICE"
echo "============================================"

# Download Piper voice if needed
mkdir -p "$VOICES_DIR"
VOICE_FILE="$VOICES_DIR/${VOICE}.onnx"

if [ ! -f "$VOICE_FILE" ]; then
    echo "Downloading Piper voice: $VOICE..."
    LANG=$(echo "$VOICE" | cut -d'-' -f1)
    LANG_CODE=$(echo "$VOICE" | cut -d'_' -f1)
    SPEAKER=$(echo "$VOICE" | cut -d'-' -f2)
    QUALITY=$(echo "$VOICE" | cut -d'-' -f3)

    BASE_URL="https://huggingface.co/rhasspy/piper-voices/resolve/main"
    curl -L -o "$VOICE_FILE" \
        "$BASE_URL/$LANG_CODE/${VOICE}/$QUALITY/${VOICE}.onnx"
    curl -L -o "${VOICE_FILE}.json" \
        "$BASE_URL/$LANG_CODE/${VOICE}/$QUALITY/${VOICE}.onnx.json"
    echo "Voice downloaded."
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "Generating $COUNT synthetic samples..."

$CONDA_PYTHON << EOF
import subprocess
import os
import sys

wake_word = "$WAKE_WORD"
count = $COUNT
model = "$VOICE_FILE"
output_dir = "$OUTPUT_DIR"

# Variations to make model more robust
base_variations = [
    wake_word,
    wake_word + "!",
    "эй " + wake_word,
    "привет " + wake_word,
    wake_word + " слушай",
]

# Repeat to reach desired count
variations = (base_variations * (count // len(base_variations) + 1))[:count]

print(f"Generating {len(variations)} samples...")

for i, text in enumerate(variations):
    outfile = os.path.join(output_dir, f"synthetic_{i:04d}.wav")
    result = subprocess.run(
        ["piper", "--model", model, "--output_file", outfile],
        input=text.encode(),
        capture_output=True
    )
    if result.returncode != 0:
        print(f"Warning: failed on sample {i}: {result.stderr.decode()[:100]}")

    if i % 50 == 0:
        print(f"  {i}/{len(variations)} samples generated", flush=True)

print(f"Done! {len(variations)} synthetic samples in {output_dir}")
EOF

# Convert all samples to correct format (16kHz mono 16-bit)
echo "Converting samples to 16kHz mono..."
cd "$OUTPUT_DIR"
for f in *.wav; do
    sox "$f" -r 16000 -c 1 -b 16 "fixed_$f" 2>/dev/null && \
        rm "$f" && mv "fixed_$f" "$f"
done

TOTAL=$(ls "$OUTPUT_DIR"/*.wav 2>/dev/null | wc -l)
echo ""
echo "============================================"
echo " Done! $TOTAL synthetic samples ready."
echo "============================================"
echo ""
echo "Next step: bash scripts/04_train.sh --wake-word $WAKE_WORD"
