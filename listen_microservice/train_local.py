"""Offline fine-tuning & validation gate for models/dhatri.onnx."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from openwakeword.model import Model
from scipy.signal import resample
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from listen_microservice.wake_word_detector import (  # noqa: E402
    compute_rms,
    condition_full_clip,
)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

MODEL_PATH = os.path.join(BASE_DIR, "models", "dhatri.onnx")
BACKUP_PATH = os.path.join(BASE_DIR, "models", "dhatri_backup.onnx")
CANDIDATE_PATH = os.path.join(BASE_DIR, "models", "dhatri_candidate.onnx")
SAMPLES_DIR = os.path.join(BASE_DIR, "user_samples")
NEGATIVES_DIR = os.path.join(SAMPLES_DIR, "negatives")
SPEECH_SAMPLE = os.path.join(PROJECT_DIR, "speak_microservice", "default_voice.wav")
ALT_SPEECH_SAMPLE = os.path.join(PROJECT_DIR, "speak_microservice", "test_reference.wav")

HARD_NEGATIVE_PHRASES = [
    "That tree",
    "Doctor",
    "Battery",
    "Data",
    "Daughter",
    "The three",
    "Thirty",
    "Dirty",
    "Matter",
    "Water",
    "Hello how are you doing today",
    "What is the weather like outside right now",
    "Tell me a story about space exploration",
    "Let me think about that for a moment",
    "Could you clarify what you mean by that",
    "Sure, I can help you with that right away",
    "The weather is looking pretty clear today",
    "Do you want me to open the settings",
    "Wait a second, let me check",
]


class DhatriClassifier(nn.Module):
    """Matches the 2-layer MLP classifier topology of OpenWakeWord dhatri.onnx."""

    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(1536, 128)
        self.layernorm1 = nn.LayerNorm(128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.layer2 = nn.Linear(128, 1)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.layer1(x)
        x = self.layernorm1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.layer2(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))


# --- Minimal ONNX Protobuf Tensor Reader / Patcher (avoids `onnx` package requirement) ---

def _decode_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _iter_fields(buf: bytes):
    pos = 0
    while pos < len(buf):
        tag, p = _decode_varint(buf, pos)
        fn, wt = tag >> 3, tag & 0x07
        if wt == 0:
            v, end = _decode_varint(buf, p)
        elif wt == 2:
            ln, start = _decode_varint(buf, p)
            end = start + ln
            v = buf[start:end]
        elif wt == 5:
            end = p + 4
            v = buf[p:end]
        elif wt == 1:
            end = p + 8
            v = buf[p:end]
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wt}")
        yield fn, wt, pos, end, v
        pos = end


def _read_onnx_weights(onnx_path: str) -> Dict[str, np.ndarray]:
    with open(onnx_path, "rb") as fh:
        data = fh.read()

    weights: Dict[str, np.ndarray] = {}
    for fn, _, _, _, val in _iter_fields(data):
        if fn != 7:
            continue
        for gfn, _, _, _, gval in _iter_fields(val):
            if gfn != 5:
                continue
            name, dims, raw = None, [], None
            for tfn, twt, _, _, tval in _iter_fields(gval):
                if tfn == 8:
                    name = tval.decode("utf-8")
                elif tfn == 9:
                    raw = tval
                elif tfn == 1:
                    if twt == 0:
                        dims.append(tval)
                    else:
                        q = 0
                        while q < len(tval):
                            dim, q = _decode_varint(tval, q)
                            dims.append(dim)
            if name and raw is not None and dims:
                weights[name] = np.frombuffer(raw, dtype=np.float32).reshape(dims).copy()
    return weights


def _patch_onnx_weights(
    template_path: str, out_path: str, new_weights: Dict[str, np.ndarray]
) -> None:
    with open(template_path, "rb") as fh:
        data = fh.read()

    out_model = bytearray()
    for fn, _, s, e, val in _iter_fields(data):
        if fn != 7:
            out_model.extend(data[s:e])
            continue
        out_graph = bytearray()
        for gfn, _, gs, ge, gval in _iter_fields(val):
            if gfn != 5:
                out_graph.extend(val[gs:ge])
                continue
            name = None
            for tfn, _, _, _, tval in _iter_fields(gval):
                if tfn == 8:
                    name = tval.decode("utf-8")
                    break
            if name not in new_weights:
                out_graph.extend(val[gs:ge])
                continue

            raw_bytes = np.asarray(new_weights[name], dtype="<f4").tobytes()
            out_tensor = bytearray()
            replaced = False
            for tfn, _, ts, te, _ in _iter_fields(gval):
                if tfn == 9:
                    out_tensor.extend(_encode_varint((9 << 3) | 2))
                    out_tensor.extend(_encode_varint(len(raw_bytes)))
                    out_tensor.extend(raw_bytes)
                    replaced = True
                else:
                    out_tensor.extend(gval[ts:te])
            if not replaced:
                out_tensor.extend(_encode_varint((9 << 3) | 2))
                out_tensor.extend(_encode_varint(len(raw_bytes)))
                out_tensor.extend(raw_bytes)
            out_graph.extend(_encode_varint((5 << 3) | 2))
            out_graph.extend(_encode_varint(len(out_tensor)))
            out_graph.extend(out_tensor)

        out_model.extend(_encode_varint((7 << 3) | 2))
        out_model.extend(_encode_varint(len(out_graph)))
        out_model.extend(out_graph)

    with open(out_path, "wb") as fh:
        fh.write(bytes(out_model))

    # Validate loadability with ONNX Runtime immediately
    ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])


def load_weights_from_onnx(model: DhatriClassifier, onnx_path: str) -> None:
    weights = _read_onnx_weights(onnx_path)
    with torch.no_grad():
        model.layer1.weight.copy_(torch.from_numpy(weights["base.layer1.weight"]))
        model.layer1.bias.copy_(torch.from_numpy(weights["base.layer1.bias"]))
        model.layernorm1.weight.copy_(torch.from_numpy(weights["base.layernorm1.weight"]))
        model.layernorm1.bias.copy_(torch.from_numpy(weights["base.layernorm1.bias"]))
        model.layer2.weight.copy_(torch.from_numpy(weights["base.layer2.weight"]))
        model.layer2.bias.copy_(torch.from_numpy(weights["base.layer2.bias"]))


def save_weights_to_onnx(
    model: DhatriClassifier, template_onnx_path: str, out_onnx_path: str
) -> None:
    weights = {
        "base.layer1.weight": model.layer1.weight.detach().cpu().numpy(),
        "base.layer1.bias": model.layer1.bias.detach().cpu().numpy(),
        "base.layernorm1.weight": model.layernorm1.weight.detach().cpu().numpy(),
        "base.layernorm1.bias": model.layernorm1.bias.detach().cpu().numpy(),
        "base.layer2.weight": model.layer2.weight.detach().cpu().numpy(),
        "base.layer2.bias": model.layer2.bias.detach().cpu().numpy(),
    }
    _patch_onnx_weights(template_onnx_path, out_onnx_path, weights)


# --- Audio Preprocessing & Feature Extraction ---

def load_clean_wav(path: str) -> np.ndarray:
    """Load WAV, resample to 16kHz, strip legacy startup hardware pop, and DC-block."""
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    if sr != 16000 and arr.size > 0:
        num_target = int(len(arr) * 16000 / sr)
        arr = resample(arr.astype(np.float32), num_target)
        arr = np.clip(arr, -32768, 32767).astype(np.int16)

    # Strip legacy mic-open DC transient pop if present in older recordings
    if len(arr) > 4800 and int(np.max(np.abs(arr[:3200]))) > 8000:
        arr = arr[4000:]

    return condition_full_clip(arr, sample_rate=16000)


def extract_features_clean(oww: Model, audio_np: np.ndarray) -> List[np.ndarray]:
    """
    Flush with 2.0s clean silence before feeding audio_np so OWW's random-noise reset
    embeddings never leak into training windows. Returns one (16, 96) window per 80ms chunk.
    """
    n_chunks = len(audio_np) // 1280
    if n_chunks == 0:
        return []

    usable = audio_np[: n_chunks * 1280]
    padded = np.concatenate([np.zeros(25600, dtype=np.int16), usable])
    oww.preprocessor(padded)
    buf = oww.preprocessor.feature_buffer

    features: List[np.ndarray] = []
    start_idx = max(16, len(buf) - n_chunks)
    for end_idx in range(start_idx + 1, len(buf) + 1):
        features.append(buf[end_idx - 16 : end_idx].copy())
    return features


def find_active_word_end_chunk(audio_np: np.ndarray) -> Optional[int]:
    """Locate the speech energy peak chunk index; reject near-silent clips."""
    chunk_rms = [
        compute_rms(audio_np[i : i + 1280])
        for i in range(0, len(audio_np) - 1279, 1280)
    ]
    if not chunk_rms:
        return None
    median_rms = float(np.median(chunk_rms))
    peak_rms = max(chunk_rms)
    if peak_rms < max(median_rms * 1.6, 180.0):
        return None
    # Last chunk above 45% of peak captures the end of the wake word cleanly
    threshold = max(peak_rms * 0.45, median_rms * 1.5)
    active = [idx for idx, r in enumerate(chunk_rms) if r >= threshold]
    return active[-1] if active else int(np.argmax(chunk_rms))


def augment_positive(audio_np: np.ndarray) -> List[np.ndarray]:
    """Generate clean volume, speed, and realistic room-noise augmentations."""
    augmented = [audio_np]
    for gain in (0.25, 0.5, 0.8, 1.4):
        scaled = np.clip(audio_np.astype(np.float32) * gain, -32768, 32767).astype(np.int16)
        augmented.append(scaled)
    for sigma in (80.0, 200.0, 350.0):
        noisy = audio_np.astype(np.float32) + np.random.normal(0, sigma, len(audio_np))
        augmented.append(np.clip(noisy, -32768, 32767).astype(np.int16))
    for rate in (0.85, 1.15):
        idx = np.linspace(0, len(audio_np) - 1, int(len(audio_np) * rate))
        stretched = np.interp(idx, np.arange(len(audio_np)), audio_np.astype(np.float32))
        augmented.append(np.clip(stretched, -32768, 32767).astype(np.int16))
    return augmented


def synthesize_sapi_hard_negatives(tmp_dir: str) -> List[Tuple[str, np.ndarray]]:
    """Synthesize confusable English phrases via Windows SAPI when available."""
    if sys.platform != "win32":
        return []
    ps_file = os.path.join(tmp_dir, "gen_neg.ps1")
    lines = [
        "Add-Type -AssemblyName System.Speech",
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono)",
    ]
    wav_paths = []
    for idx, phrase in enumerate(HARD_NEGATIVE_PHRASES):
        wp = os.path.join(tmp_dir, f"neg_{idx}.wav")
        wav_paths.append((phrase, wp))
        lines.append(f'$s.SetOutputToWaveFile("{wp}", $fmt)')
        lines.append(f'$s.Speak("{phrase}")')
    lines.append("$s.SetOutputToDefaultAudioDevice()")
    with open(ps_file, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps_file],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []

    clips: List[Tuple[str, np.ndarray]] = []
    for phrase, wp in wav_paths:
        if os.path.exists(wp):
            clips.append((phrase, load_clean_wav(wp)))
    return clips


def _collect_positive_features(
    oww: Model, wav_files: List[str]
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    X_pos: List[np.ndarray] = []
    X_neg_ambient: List[np.ndarray] = []
    pad_tail = np.zeros(9600, dtype=np.int16)  # 0.6s trailing silence for OWW window

    for fpath in wav_files:
        base_audio = load_clean_wav(fpath)
        if find_active_word_end_chunk(base_audio) is None:
            print(f"    [Skip] {os.path.basename(fpath)} lacked clear speech energy.")
            continue

        for var in augment_positive(base_audio):
            padded = np.concatenate([var, pad_tail])
            end_chunk = find_active_word_end_chunk(var)
            if end_chunk is None:
                continue
            feats = extract_features_clean(oww, padded)
            # Peak OWW score occurs at word end through +3 frames (0..240ms post-word)
            start_i = max(0, end_chunk)
            stop_i = min(len(feats), end_chunk + 4)
            for w in feats[start_i:stop_i]:
                X_pos.append(w)
            # Pre-speech silence windows if present
            if end_chunk >= 4:
                for w in feats[: min(2, end_chunk - 3)]:
                    X_neg_ambient.append(w)
    return X_pos, X_neg_ambient


def _collect_negative_features(
    oww: Model, sapi_clips: List[Tuple[str, np.ndarray]]
) -> List[np.ndarray]:
    X_neg: List[np.ndarray] = []

    # 1. Synthetic noise & silence
    for sigma in (0, 25, 75, 150, 300, 600, 1000):
        for _ in range(3):
            audio = (
                np.zeros(32000, dtype=np.int16)
                if sigma == 0
                else np.clip(np.random.normal(0, sigma, 32000), -32768, 32767).astype(np.int16)
            )
            X_neg.extend(extract_features_clean(oww, audio))

    # 2. Personal recorded negatives + reference voices
    neg_paths = sorted(glob.glob(os.path.join(NEGATIVES_DIR, "*.wav")))
    for extra in (SPEECH_SAMPLE, ALT_SPEECH_SAMPLE):
        if os.path.exists(extra):
            neg_paths.append(extra)
    for npath in neg_paths:
        arr = load_clean_wav(npath)
        for st in range(0, max(1, len(arr) - 12800), 16000):
            clip = arr[st : st + 32000]
            if len(clip) >= 12800:
                X_neg.extend(extract_features_clean(oww, clip))

    # 3. Synthesized hard-negative phrases
    pad = np.zeros(12800, dtype=np.int16)
    for _, arr in sapi_clips:
        X_neg.extend(extract_features_clean(oww, np.concatenate([arr, pad])))

    return X_neg


def _evaluate_candidate(
    model_path: str,
    val_wavs: List[str],
    sapi_clips: List[Tuple[str, np.ndarray]],
) -> bool:
    """Validation gate: verify noisy recall and hard-negative rejection."""
    oww = Model(wakeword_models=[model_path], inference_framework="onnx", vad_threshold=0.0)
    sil = np.zeros(16000 * 2, dtype=np.int16)

    def max_score(arr: np.ndarray) -> float:
        for i in range(0, len(sil), 1280):
            oww.predict(sil[i : i + 1280])
        seq = np.concatenate([arr, sil])
        best = 0.0
        for i in range(0, len(seq) - 1279, 1280):
            sc = float(list(oww.predict(seq[i : i + 1280]).values())[0])
            best = max(best, sc)
        return best

    clean_pass = 0
    noisy_pass = 0
    valid_val = 0
    for fpath in val_wavs:
        arr = load_clean_wav(fpath)
        if find_active_word_end_chunk(arr) is None:
            continue
        valid_val += 1
        if max_score(arr) >= 0.30:
            clean_pass += 1
        noisy = np.clip(
            arr.astype(np.float32) * 0.5 + np.random.normal(0, 100.0, len(arr)),
            -32768,
            32767,
        ).astype(np.int16)
        if max_score(noisy) >= 0.30:
            noisy_pass += 1

    fp_failures = []
    for phrase, arr in sapi_clips:
        sc = max_score(arr)
        if sc >= 0.30:
            fp_failures.append((phrase, round(sc, 3)))

    noise_arr = np.clip(np.random.normal(0, 200, 32000), -32768, 32767).astype(np.int16)
    noise_max = max_score(noise_arr)

    clean_rate = clean_pass / max(1, valid_val)
    noisy_rate = noisy_pass / max(1, valid_val)
    print(f"\n[Validation Gate]")
    print(f"  Clean val recall : {clean_pass}/{valid_val} ({clean_rate * 100:.1f}%)")
    print(f"  Noisy val recall : {noisy_pass}/{valid_val} ({noisy_rate * 100:.1f}%)")
    print(f"  Noise max score  : {noise_max:.3f}")
    print(f"  Hard-neg FP >=0.3: {fp_failures}")

    return clean_rate >= 0.85 and noisy_rate >= 0.65 and noise_max < 0.15 and len(fp_failures) == 0


def main() -> None:
    print("=" * 65)
    print("        AUTOMATED LOCAL TRAINING FOR 'DHATRI' WAKE WORD       ")
    print("=" * 65)

    if not os.path.exists(BACKUP_PATH) and os.path.exists(MODEL_PATH):
        print(f"Creating backup of original model -> {BACKUP_PATH}")
        shutil.copy(MODEL_PATH, BACKUP_PATH)
    if not os.path.exists(BACKUP_PATH):
        print(f"[ERROR] Base template ONNX model not found at {BACKUP_PATH}")
        return

    wav_files = sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.wav")))
    if len(wav_files) < 5:
        print("[ERROR] Need at least 5 WAV recordings in user_samples/. Run record_samples.py first.")
        return

    split_idx = max(1, int(len(wav_files) * 0.8))
    train_wavs = wav_files[:split_idx]
    val_wavs = wav_files[split_idx:] or wav_files[-3:]

    print(f"\n[1] Initializing OpenWakeWord feature extractor ({len(train_wavs)} train / {len(val_wavs)} val)...")
    oww = Model(wakeword_models=[BACKUP_PATH], inference_framework="onnx")

    with tempfile.TemporaryDirectory() as tmp_dir:
        sapi_clips = synthesize_sapi_hard_negatives(tmp_dir)
        print(f"[2] Extracting positive & negative features (SAPI hard negatives: {len(sapi_clips)})...")
        X_pos, X_neg_amb = _collect_positive_features(oww, train_wavs)
        X_neg = X_neg_amb + _collect_negative_features(oww, sapi_clips)

        if not X_pos or not X_neg:
            print("[ERROR] Insufficient valid speech samples to train.")
            return

        print(f"    Positives: {len(X_pos)} | Negatives: {len(X_neg)}")
        X_all = torch.cat(
            [
                torch.from_numpy(np.array(X_pos, dtype=np.float32)),
                torch.from_numpy(np.array(X_neg, dtype=np.float32)),
            ],
            dim=0,
        )
        y_all = torch.cat(
            [
                torch.ones((len(X_pos), 1), dtype=torch.float32),
                torch.zeros((len(X_neg), 1), dtype=torch.float32),
            ],
            dim=0,
        )

        loader = DataLoader(TensorDataset(X_all, y_all), batch_size=64, shuffle=True)
        model = DhatriClassifier(dropout=0.2)
        load_weights_from_onnx(model, BACKUP_PATH)

        # Penalize false positives more heavily than misses
        pos_weight = torch.tensor([0.35], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=2e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)

        print("\n[3] Training classifier...")
        model.train()
        for epoch in range(1, 26):
            total_loss = 0.0
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(model.forward_logits(bx), by)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
            scheduler.step()
            if epoch % 5 == 0 or epoch == 1:
                print(f"    Epoch {epoch:2d}/25 — Loss: {total_loss / len(loader):.4f}")

        model.eval()
        save_weights_to_onnx(model, BACKUP_PATH, CANDIDATE_PATH)
        passed = _evaluate_candidate(CANDIDATE_PATH, val_wavs, sapi_clips)
        if passed:
            shutil.move(CANDIDATE_PATH, MODEL_PATH)
            print(f"\n[OK] Validation gate PASSED! Updated -> {MODEL_PATH}")
        else:
            print(
                f"\n[WARNING] Validation gate FAILED; kept existing {MODEL_PATH} untouched.\n"
                f"Candidate saved for inspection at {CANDIDATE_PATH}.\n"
                "Record personal negative speech via record_samples.py and re-run."
            )


if __name__ == "__main__":
    main()
