#!/bin/bash
# =============================================================================
# 04_train.sh
# Complete wake word training pipeline for openWakeWord on Jetson Orin NX
# =============================================================================

set -e

WAKE_WORD="ey_kuzya"
CONDA_PYTHON="$HOME/miniforge3/envs/wakeword/bin/python3"
BASE_DIR="$HOME/openwakeword-training"
SAMPLES_DIR="$BASE_DIR/synthetic_samples"
OUTPUT_DIR="$BASE_DIR/output"
MODELS_DIR=$($CONDA_PYTHON -c "import openwakeword, os; print(os.path.join(os.path.dirname(openwakeword.__file__), 'resources/models'))")

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --wake-word) WAKE_WORD="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

FEATURE_DIR="$OUTPUT_DIR/$WAKE_WORD"
CONFIG="$BASE_DIR/training_config.yaml"

echo "============================================"
echo " Wake Word Training Pipeline"
echo " Wake word: $WAKE_WORD"
echo "============================================"

# -----------------------------------------------------------------------
# Preflight checks
# -----------------------------------------------------------------------
echo "[0/5] Preflight checks..."

# Check samples exist
SAMPLE_COUNT=$(ls "$SAMPLES_DIR"/*.wav 2>/dev/null | wc -l)
if [ "$SAMPLE_COUNT" -lt 50 ]; then
    echo "ERROR: Need at least 50 wav samples in $SAMPLES_DIR"
    echo "Run: bash scripts/03_generate_synthetic.sh --wake-word $WAKE_WORD"
    exit 1
fi
echo "  Found $SAMPLE_COUNT voice samples."

# Stop Ollama to free memory
echo "  Stopping Ollama to free GPU memory..."
sudo systemctl stop ollama 2>/dev/null || true

# Drop caches
sudo sync && echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
FREE_MEM=$(free -m | awk 'NR==2{print $7}')
echo "  Available memory: ${FREE_MEM}MB"

# -----------------------------------------------------------------------
# Step 1: Create directory structure
# -----------------------------------------------------------------------
echo "[1/5] Creating directory structure..."
mkdir -p "$FEATURE_DIR/positive_train"
mkdir -p "$FEATURE_DIR/positive_test"
mkdir -p "$FEATURE_DIR/negative_train"
mkdir -p "$FEATURE_DIR/negative_test"
mkdir -p "$OUTPUT_DIR"

# Split samples: 90% train, 10% test
TRAIN_COUNT=$(echo "$SAMPLE_COUNT * 9 / 10" | bc)
TEST_COUNT=$(echo "$SAMPLE_COUNT - $TRAIN_COUNT" | bc)

echo "  Splitting: $TRAIN_COUNT train, $TEST_COUNT test"
ls "$SAMPLES_DIR"/*.wav | head -$TRAIN_COUNT | \
    xargs -I{} cp {} "$FEATURE_DIR/positive_train/"
ls "$SAMPLES_DIR"/*.wav | tail -$TEST_COUNT | \
    xargs -I{} cp {} "$FEATURE_DIR/positive_test/"

# Add one negative sample (required by pipeline)
ls "$SAMPLES_DIR"/*.wav | head -1 | \
    xargs -I{} cp {} "$FEATURE_DIR/negative_train/"

echo "  Done."

# -----------------------------------------------------------------------
# Step 2: Generate training config
# -----------------------------------------------------------------------
echo "[2/5] Generating training config..."

cat > "$CONFIG" << YAML
target_phrase:
  - "$WAKE_WORD"
model_name: "$WAKE_WORD"
model_type: "dnn"
layer_size: 128
feature_extractor: "$MODELS_DIR/embedding_model.onnx"
melspectrogram_model_path: "$MODELS_DIR/melspectrogram.onnx"
output_dir: "$OUTPUT_DIR"
n_epochs: 100
batch_size: 8
batch_n_per_class:
  positive: 8
  adversarial_negative: 8
learning_rate: 0.001
val_split: 0.1
tts_batch_size: 100
n_samples: 500
n_speaker_ids: 200
combine_positive_training_data: true
positive_target_weight: 1
max_negative_weight: 1
target_sampling_rate: 16000
total_length: 16000
steps_per_epoch: 100
warmup_steps: 10
augmentation_rounds: 1
augmentation_batch_size: 8
steps: 1000
target_false_positives_per_hour: 0.5
false_positive_validation_data_path: "$FEATURE_DIR/false_positive_validation_data.npy"
piper_sample_generator_path: "$HOME/piper-sample-generator"
feature_data_files:
  positive: "$FEATURE_DIR/positive_features_train.npy"
  adversarial_negative: "$FEATURE_DIR/negative_features_train.npy"
negative_training_data_dirs: []
negative_training_data_weights: []
rir_paths: []
rir_paths_duplication_rate: []
background_paths: []
background_paths_duplication_rate: []
adversarial_training_data_dirs: []
adversarial_training_data_weights: []
YAML

echo "  Config written to $CONFIG"

# -----------------------------------------------------------------------
# Step 3: Create initial numpy files
# -----------------------------------------------------------------------
echo "[3/5] Creating initial data files..."
$CONDA_PYTHON << EOF
import numpy as np, os

feature_dir = "$FEATURE_DIR"

# False positive validation data (flat embeddings, will be windowed)
fp = np.random.randn(500, 96).astype(np.float32) * 0.1
np.save(os.path.join(feature_dir, "false_positive_validation_data.npy"), fp)

# Placeholder negative features (will be overwritten by augment step)
neg = np.random.randn(100, 16, 96).astype(np.float32) * 0.1
np.save(os.path.join(feature_dir, "negative_features_train.npy"), neg)
np.save(os.path.join(feature_dir, "negative_features_test.npy"), neg[:20])

print("Data files created.")
EOF

# -----------------------------------------------------------------------
# Step 4: Augment clips (generates feature .npy files)
# -----------------------------------------------------------------------
echo "[4/5] Running augmentation (generates feature files)..."
echo "  This takes ~5 minutes..."

# Delete any existing feature files to force regeneration
rm -f "$FEATURE_DIR/positive_features_train.npy"
rm -f "$FEATURE_DIR/positive_features_test.npy"

$CONDA_PYTHON -m openwakeword.train \
    --training_config "$CONFIG" \
    --augment_clips 2>&1 | grep -v "W:onnxruntime\|FutureWarning\|UserWarning\|warnings.warn\|>>>" || true

# Verify correct shape
$CONDA_PYTHON << EOF
import numpy as np
p = np.load("$FEATURE_DIR/positive_features_train.npy")
print(f"  Feature shape: {p.shape} (expected: (N, 16, 96))")
assert p.shape[1] == 16 and p.shape[2] == 96, \
    f"Wrong shape! Got {p.shape}, expected (N, 16, 96)"
print("  Shape verified OK.")
EOF

# -----------------------------------------------------------------------
# Step 5: Train the model
# -----------------------------------------------------------------------
echo "[5/5] Training model..."
echo "  This takes 15-30 minutes on Jetson GPU..."
echo "  Watch progress with: tail -f ~/training.log"
echo ""

$CONDA_PYTHON -m openwakeword.train \
    --training_config "$CONFIG" \
    --train_model 2>&1 | tee "$HOME/training.log" | \
    grep -v "W:onnxruntime\|FutureWarning\|UserWarning\|warnings.warn\|DEBUG:hSpy" || true

# -----------------------------------------------------------------------
# Verify output
# -----------------------------------------------------------------------
echo ""
if [ -f "$OUTPUT_DIR/${WAKE_WORD}.onnx" ]; then
    echo "============================================"
    echo " SUCCESS! Model trained!"
    echo "============================================"
    echo ""
    echo " Model: $OUTPUT_DIR/${WAKE_WORD}.onnx"
    echo ""
    echo "Next step:"
    echo "  bash scripts/05_deploy.sh --nuc-ip YOUR_NUC_IP --wake-word $WAKE_WORD"
else
    echo "ERROR: Model file not found at $OUTPUT_DIR/${WAKE_WORD}.onnx"
    echo "Check training log: cat ~/training.log"
    exit 1
fi

# Restart Ollama
sudo systemctl start ollama 2>/dev/null || true
