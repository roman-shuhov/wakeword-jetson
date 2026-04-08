# Troubleshooting Guide
## Every Error Encountered and Its Fix

This documents every error hit during development, in order of occurrence.

---

## Environment Setup Errors

### `No module named 'torch'`
**Cause:** Using wrong Python (system or base conda instead of wakeword env)
**Fix:** Always use explicit path:
```bash
~/miniforge3/envs/wakeword/bin/python3
~/miniforge3/envs/wakeword/bin/pip
```

### `libcudart.so.13: cannot open shared object file`
**Cause:** torchaudio installed from PyPI requires CUDA 13, but JetPack 6.2 has CUDA 12.6
**Fix:** Install torchaudio from Jetson AI Lab index, or use CPU-only version:
```bash
~/miniforge3/envs/wakeword/bin/pip install torchaudio \
  --index-url https://download.pytorch.org/whl/cpu --no-deps
```
Note: For GPU torchaudio, build from source (v2.5.0) after installing cuSPARSELt.

### `libcusparseLt.so.0: cannot open shared object file`
**Cause:** PyTorch 2.5 requires cuSPARSELt which isn't included in JetPack 6.2
**Fix:**
```bash
CUSPARSELT_URL="https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-aarch64"
CUSPARSELT_VERSION="0.7.1.0"
CUSPARSELT_NAME="libcusparse_lt-linux-aarch64-${CUSPARSELT_VERSION}-archive"
mkdir -p /tmp/cusparselt && cd /tmp/cusparselt
curl --retry 3 -OLs "${CUSPARSELT_URL}/${CUSPARSELT_NAME}.tar.xz"
tar xf "${CUSPARSELT_NAME}.tar.xz"
sudo cp -a "${CUSPARSELT_NAME}/include/"* /usr/local/cuda/include/
sudo cp -a "${CUSPARSELT_NAME}/lib/"* /usr/local/cuda/lib64/
sudo ldconfig
```

### `No module named 'pkg_resources'`
**Cause:** setuptools version incompatibility
**Fix:**
```bash
~/miniforge3/envs/wakeword/bin/pip install "setuptools<67"
```

### `numpy.dtype size changed, may indicate binary incompatibility`
**Cause:** Mixing NumPy 2.x with packages compiled for NumPy 1.x
**Fix:**
```bash
~/miniforge3/envs/wakeword/bin/pip install "numpy<2" --force-reinstall
```

---

## Config Errors (KeyError)

All these were missing fields in the YAML config. They all have the same fix pattern:
add the missing key. The complete config is in `config/training_config_template.yaml`.

| KeyError | Fix |
|---|---|
| `model_name` | Add `model_name: "your_wake_word"` |
| `rir_paths` | Add `rir_paths: []` |
| `background_paths_duplication_rate` | Add `background_paths_duplication_rate: []` |
| `model_type` | Add `model_type: "dnn"` (not "linear"!) |
| `layer_size` | Add `layer_size: 128` |
| `tts_batch_size` | Add `tts_batch_size: 100` |
| `feature_data_files` | Add `feature_data_files: {}` initially, then set properly |
| `batch_n_per_class` | Must be a **dict**: `{positive: 8, adversarial_negative: 8}` NOT an integer |
| `steps` | Add `steps: 1000` |
| `target_false_positives_per_hour` | Add `target_false_positives_per_hour: 0.5` |
| `augmentation_rounds` | Add `augmentation_rounds: 1` |
| `augmentation_batch_size` | Add `augmentation_batch_size: 8` |

---

## Training Errors

### `ValueError: high <= 0`
**Cause:** Training script can't find wav files in the expected directory
**Fix:** The script reads from `output/WAKE_WORD/positive_test/` not from your samples dir.
Copy files to the correct location:
```bash
mkdir -p ~/openwakeword-training/output/ey_kuzya/positive_train
mkdir -p ~/openwakeword-training/output/ey_kuzya/positive_test
ls ~/openwakeword-training/synthetic_samples/*.wav | head -500 | \
  xargs -I{} cp {} ~/openwakeword-training/output/ey_kuzya/positive_train/
ls ~/openwakeword-training/synthetic_samples/*.wav | tail -59 | \
  xargs -I{} cp {} ~/openwakeword-training/output/ey_kuzya/positive_test/
```

### `ValueError: Error! Clip does not have the correct sample rate!`
**Cause:** WAV files are not 16kHz
**Fix:**
```bash
cd ~/openwakeword-training/output/ey_kuzya/positive_train
for f in *.wav; do
  sox "$f" -r 16000 -c 1 -b 16 "fixed_$f" && rm "$f" && mv "fixed_$f" "$f"
done
```

### `RuntimeError: mat1 and mat2 shapes cannot be multiplied (4x24576 and 1536x128)`
**Cause:** `total_length: 32000` produces features with 256 time steps, not 16
**Fix:** Change to `total_length: 16000` in config, then delete and regenerate features:
```bash
rm ~/openwakeword-training/output/ey_kuzya/positive_features_*.npy
# Re-run augment_clips step
```

### `KeyError: 'negative'` (in DataLoader)
**Cause:** `batch_n_per_class` is an integer, not a dict
**Fix:** Change config to:
```yaml
batch_n_per_class:
  positive: 8
  adversarial_negative: 8
```

### `Killed` (at 5/1000 steps)
**Cause:** Out of memory. The Jetson runs out of RAM during training.
**Fix:**
1. Add swap: `sudo fallocate -l 8G /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile`
2. Stop Ollama: `sudo systemctl stop ollama`
3. Reduce batch sizes to 8
4. Patch train.py to use `num_workers=0`

### `AttributeError: 'Model' object has no attribute 'model'`
**Cause:** PyTorch version incompatibility
**Fix:** Install Jetson-specific PyTorch wheel:
```bash
~/miniforge3/envs/wakeword/bin/pip install --no-cache \
  https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl
```

### `FileNotFoundError: positive_features_test.npy`
**Cause:** `augment_clips` skips if features already exist
**Fix:**
```bash
rm ~/openwakeword-training/output/ey_kuzya/positive_features_*.npy
# Re-run augment_clips
```

### `OnnxExporterError: Module onnx is not installed!`
**Cause:** onnx package not installed
**Fix:**
```bash
~/miniforge3/envs/wakeword/bin/pip install onnx
```

---

## Shape Issues

The most confusing aspect of this pipeline is data shapes. Here's the complete reference:

| File | Required Shape | Notes |
|---|---|---|
| `positive_features_train.npy` | `(N, 16, 96)` | Generated by augment_clips |
| `positive_features_test.npy` | `(N, 16, 96)` | Generated by augment_clips |
| `negative_features_train.npy` | `(N, 16, 96)` | Generated by augment_clips |
| `negative_features_test.npy` | `(N, 16, 96)` | Generated by augment_clips |
| `false_positive_validation_data.npy` | `(N, 96)` | **Flat!** Gets windowed to `(N-16, 16, 96)` internally |

---

## Platform-Specific Notes

### Kokoro TTS
- Kokoro does NOT support Russian language
- The `CoreWorxLab/openwakeword-training` repo uses Kokoro — don't use it for Russian
- Use Piper TTS with `ru_RU-irina-medium` voice instead

### Google Colab Notebook
- The official openWakeWord Colab notebook (`automatic_model_training_simple.ipynb`) is broken
- `generate_samples is not defined` error occurs because cells must be run in order
- For non-English languages, the Colab approach is unreliable
- Training directly on Jetson with Piper TTS is more reliable

### pypi.jetson-ai-lab.dev / pypi.jetson-ai-lab.io
- These domains are intermittently unreachable
- Download wheels directly when possible
- Mirror: use NVIDIA's official CDN for PyTorch wheels
