"""Project Dhatri Offline TTS Engine (MeloTTS + OpenVoice V2).

Optimized for low-latency, natural English speech on 4 GB CUDA GPUs and CPU fallback:
- English-only MeloTTS import stubbing + pre-warmed FP16 BERT prosody encoder
- Enhanced English G2P (contractions, acronyms, homographs, Dhatri/Hardik lexicon)
- Smart Clone Bypass: skips redundant OpenVoice re-vocoding when target voice matches
  the active base speaker, delivering native 44.1 kHz audio and saving ~260+ MB VRAM
- Zero-copy GPU tensor resampling & conversion when custom voice cloning is active
- Scoped ffmpeg lookup (no global subprocess monkeypatch) and no WavMark overhead
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import subprocess
import threading
import time
import warnings
from typing import Any, Iterator

import numpy as np
import soundfile

# Enforce strictly offline behavior before HuggingFace/Transformers imports
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

from speak_microservice.audio_post import postprocess_audio  # noqa: E402
from speak_microservice.english_g2p import (  # noqa: E402
    install_english_only_melo_stubs,
    patch_melo_english,
    warmup_bert,
)
from speak_microservice.text_normalizer import normalize_for_speech  # noqa: E402

_BASE_SPEAKER_SES_MAP: dict[str, str] = {
    "EN-US": "en-us.pth",
    "EN-BR": "en-br.pth",
    "EN_INDIA": "en-india.pth",
    "EN-AU": "en-au.pth",
    "EN-Default": "en-default.pth",
}

_CLAUSE_SPLIT_RE = re.compile(r"(?<=,)\s+")


@contextlib.contextmanager
def _scoped_ffmpeg_subprocess():
    """Temporarily route `subprocess.run(['ffmpeg', ...])` and pydub to imageio-ffmpeg during se_extractor."""
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        yield
        return

    original_run = subprocess.run
    pydub_audio_segment = None
    original_converter = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            from pydub import AudioSegment as pydub_audio_segment

        original_converter = pydub_audio_segment.converter
        pydub_audio_segment.converter = ffmpeg_exe
    except Exception:
        pydub_audio_segment = None

    def _patched_run(*args, **kwargs):
        if args and isinstance(args[0], (list, tuple)) and args[0] and args[0][0] == "ffmpeg":
            cmd = list(args[0])
            cmd[0] = ffmpeg_exe
            args = (cmd,) + args[1:]
        return original_run(*args, **kwargs)

    subprocess.run = _patched_run
    try:
        yield
    finally:
        subprocess.run = original_run
        if pydub_audio_segment is not None:
            pydub_audio_segment.converter = original_converter


def _cosine_similarity(a: Any, b: Any) -> float:
    import torch.nn.functional as F

    return float(F.cosine_similarity(a.detach().float().flatten(), b.detach().float().flatten(), dim=0).item())


class TTSEngine:
    """Thread-safe offline TTS engine combining enhanced MeloTTS and GPU-direct OpenVoice V2."""

    def __init__(
        self,
        checkpoints_dir: str | None = None,
        cache_dir: str | None = None,
        preload_voice: str | None = None,
        *,
        base_speaker: str = "EN-US",
        clone_mode: str = "auto",
        sdp_ratio: float = 0.45,
        noise_scale: float = 0.65,
        noise_scale_w: float = 0.85,
        vc_tau: float = 0.55,
        warm_bert: bool = True,
    ) -> None:
        import logging
        import torch

        warnings.filterwarnings("ignore")
        logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.checkpoints_dir = checkpoints_dir or os.path.join(base_dir, "checkpoints_v2")
        self.cache_dir = cache_dir or os.path.join(base_dir, "embeddings_cache")
        os.makedirs(self.cache_dir, exist_ok=True)

        self._lock = threading.RLock()
        self.base_speaker = base_speaker if base_speaker in _BASE_SPEAKER_SES_MAP else "EN-US"
        self.clone_mode = clone_mode if clone_mode in ("auto", "always", "off") else "auto"
        self.sdp_ratio = float(sdp_ratio)
        self.noise_scale = float(noise_scale)
        self.noise_scale_w = float(noise_scale_w)
        self.vc_tau = float(vc_tau)

        try:
            self.device = "cuda:0" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
        except Exception:
            self.device = "cpu"
        self._use_fp16 = self.device.startswith("cuda")
        print(
            f"Initializing TTSEngine on {self.device} "
            f"(FP16={self._use_fp16}, base={self.base_speaker}, clone={self.clone_mode})..."
        )

        install_english_only_melo_stubs()
        import importlib
        import sys as _sys

        _tf_imported = importlib.import_module("transformers")
        _tf_mod = _sys.modules.get("transformers", _tf_imported)
        if not hasattr(_tf_mod, "AutoTokenizer"):
            _tf_mod = importlib.reload(_tf_mod)
        getattr(_tf_mod, "AutoTokenizer")
        getattr(_tf_mod, "AutoModelForMaskedLM")

        from melo.api import TTS

        patch_melo_english()
        self.melo_tts = TTS(language="EN", device=self.device)
        self.speaker_ids = self.melo_tts.hps.data.spk2id
        self.base_sample_rate = int(self.melo_tts.hps.data.sampling_rate)
        self.default_spkr = self._resolve_speaker_id(self.base_speaker)

        self.tone_color_converter = None
        self._resampler = None
        self._se_memory_cache: dict[str, Any] = {}
        self.source_se = self._load_base_speaker_se(self.base_speaker)

        if warm_bert:
            warmup_bert(device=self.device, use_fp16=self._use_fp16)

        self._stats: dict[str, Any] = {
            "device": self.device,
            "base_speaker": self.base_speaker,
            "clone_mode": self.clone_mode,
            "active_mode": "direct" if self.clone_mode == "off" else "pending",
            "active_sample_rate": self.base_sample_rate,
            "last_latency_ms": 0.0,
            "last_rtf": 0.0,
            "utterances_count": 0,
        }

        if preload_voice and os.path.exists(preload_voice):
            print(f"Pre-warming speaker embedding for: {preload_voice}")
            try:
                tgt_se = self.get_target_speaker_embedding(preload_voice)
                if self._should_clone(tgt_se):
                    self._ensure_converter_loaded()
            except Exception as exc:
                print(f"Warning: Failed to pre-warm voice embedding: {exc}")
        elif self.clone_mode == "always":
            self._ensure_converter_loaded()

        self._warmup_inference()
        print("TTSEngine initialization complete.")

    def _resolve_speaker_id(self, speaker_name: str) -> int:
        try:
            return int(self.speaker_ids[speaker_name])
        except (KeyError, TypeError):
            if hasattr(self.speaker_ids, "__dict__") and speaker_name in self.speaker_ids.__dict__:
                return int(self.speaker_ids.__dict__[speaker_name])
            return int(getattr(self.speaker_ids, "EN-US", 0))

    def _load_base_speaker_se(self, speaker_name: str):
        ses_file = _BASE_SPEAKER_SES_MAP.get(speaker_name, "en-us.pth")
        base_se_path = os.path.join(self.checkpoints_dir, "base_speakers", "ses", ses_file)
        if not os.path.exists(base_se_path):
            raise FileNotFoundError(f"Base speaker embedding not found at {base_se_path}")
        return self._safe_torch_load(base_se_path, self.device)

    def _ensure_converter_loaded(self):
        if self.tone_color_converter is not None:
            return self.tone_color_converter

        import torch
        import torchaudio
        from openvoice.api import OpenVoiceBaseClass, ToneColorConverter

        converter_ckpt = os.path.join(self.checkpoints_dir, "converter")
        config_path = os.path.join(converter_ckpt, "config.json")
        checkpoint_path = os.path.join(converter_ckpt, "checkpoint.pth")
        if not os.path.exists(config_path) or not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"ToneColorConverter checkpoint not found in {converter_ckpt}")

        class _NoWatermarkConverter(ToneColorConverter):
            def __init__(self, cfg_path: str, device: str):
                OpenVoiceBaseClass.__init__(self, cfg_path, device=device)
                self.watermark_model = None
                self.version = getattr(self.hps, "_version_", "v2")

        conv = _NoWatermarkConverter(config_path, device=self.device)
        ckpt = self._safe_torch_load_dict(checkpoint_path, self.device)
        conv.model.load_state_dict(ckpt["model"], strict=False)
        self.tone_color_converter = conv

        vc_sr = int(conv.hps.data.sampling_rate)
        if vc_sr != self.base_sample_rate:
            self._resampler = torchaudio.transforms.Resample(
                orig_freq=self.base_sample_rate, new_freq=vc_sr
            ).to(self.device)
        else:
            self._resampler = None
        if self._use_fp16:
            torch.cuda.empty_cache()
        return conv

    def _warmup_inference(self) -> None:
        """Execute a silent 1-word pass so CUDA kernels are compiled before the user speaks."""
        try:
            _ = self._synthesize_base_tensor("Ready.", speed=1.0)
            if self.tone_color_converter is not None:
                import torch

                dummy = torch.zeros(int(self.base_sample_rate * 0.4), device=self.device)
                tgt = next(iter(self._se_memory_cache.values()), self.source_se)
                _ = self._convert_tensor_gpu(dummy, tgt)
        except Exception:
            pass

    @staticmethod
    def _safe_torch_load(path: str, device: str):
        import torch

        try:
            return torch.load(path, map_location=device, weights_only=True).to(device)
        except TypeError:
            return torch.load(path, map_location=device).to(device)

    @staticmethod
    def _safe_torch_load_dict(path: str, device: str):
        import torch

        try:
            return torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            return torch.load(path, map_location=device)

    @staticmethod
    def _get_file_hash(filepath: str) -> str:
        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def configure(
        self,
        *,
        base_speaker: str | None = None,
        clone_mode: str | None = None,
        sdp_ratio: float | None = None,
        noise_scale: float | None = None,
        noise_scale_w: float | None = None,
        vc_tau: float | None = None,
    ) -> None:
        """Update acoustic and cloning parameters live without restarting the engine."""
        with self._lock:
            if base_speaker and base_speaker in _BASE_SPEAKER_SES_MAP and base_speaker != self.base_speaker:
                self.base_speaker = base_speaker
                self.default_spkr = self._resolve_speaker_id(base_speaker)
                self.source_se = self._load_base_speaker_se(base_speaker)
                self._stats["base_speaker"] = base_speaker
            if clone_mode in ("auto", "always", "off"):
                self.clone_mode = clone_mode
                self._stats["clone_mode"] = clone_mode
                if clone_mode == "always":
                    self._ensure_converter_loaded()
            if sdp_ratio is not None:
                self.sdp_ratio = float(max(0.0, min(1.0, sdp_ratio)))
            if noise_scale is not None:
                self.noise_scale = float(max(0.1, min(1.2, noise_scale)))
            if noise_scale_w is not None:
                self.noise_scale_w = float(max(0.1, min(1.2, noise_scale_w)))
            if vc_tau is not None:
                self.vc_tau = float(max(0.1, min(1.0, vc_tau)))

    def get_diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._stats)

    def get_target_speaker_embedding(self, ref_audio_path: str):
        """Extract or load cached target speaker embedding from `ref_audio_path`."""
        import torch

        if not os.path.exists(ref_audio_path):
            raise FileNotFoundError(f"Reference audio not found: {ref_audio_path}")

        audio_hash = self._get_file_hash(ref_audio_path)
        if audio_hash in self._se_memory_cache:
            return self._se_memory_cache[audio_hash]

        cache_path = os.path.join(self.cache_dir, f"{audio_hash}.pt")
        if os.path.exists(cache_path):
            target_se = self._safe_torch_load(cache_path, self.device)
            self._se_memory_cache[audio_hash] = target_se
            return target_se

        print(f"Extracting new speaker embedding for: {ref_audio_path}")
        conv = self._ensure_converter_loaded()
        target_dir = os.path.join(self.cache_dir, "processed")
        os.makedirs(target_dir, exist_ok=True)

        try:
            with _scoped_ffmpeg_subprocess():
                from openvoice import se_extractor

                target_se, _ = se_extractor.get_se(
                    ref_audio_path, conv, target_dir=target_dir, vad=True
                )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to extract speaker embedding from '{ref_audio_path}'. "
                f"Ensure the clip is >= 2 seconds of clear speech. Original error: {exc}"
            ) from exc

        target_se = target_se.to(self.device)
        torch.save(target_se.detach().cpu(), cache_path)
        self._se_memory_cache[audio_hash] = target_se
        print(f"Saved speaker embedding to cache: {cache_path}")
        return target_se

    def _should_clone(self, target_se: Any) -> bool:
        if self.clone_mode == "off":
            return False
        if self.clone_mode == "always":
            return True
        if target_se is None:
            return False
        # Skip redundant OpenVoice conversion when target embedding already matches base speaker
        return _cosine_similarity(target_se, self.source_se) < 0.90

    def _synthesize_base_tensor(self, text: str, speed: float = 1.0):
        import torch
        from melo import utils as melo_utils

        bert, ja_bert, phones, tones, lang_ids = melo_utils.get_text_for_tts_infer(
            text, "EN", self.melo_tts.hps, self.device, self.melo_tts.symbol_to_id
        )
        with torch.no_grad():
            x_tst = phones.to(self.device).unsqueeze(0)
            tones_t = tones.to(self.device).unsqueeze(0)
            lang_t = lang_ids.to(self.device).unsqueeze(0)
            bert_t = bert.to(self.device).unsqueeze(0)
            ja_bert_t = ja_bert.to(self.device).unsqueeze(0)
            x_len = torch.LongTensor([phones.size(0)]).to(self.device)
            speakers = torch.LongTensor([self.default_spkr]).to(self.device)
            audio_t = self.melo_tts.model.infer(
                x_tst,
                x_len,
                speakers,
                tones_t,
                lang_t,
                bert_t,
                ja_bert_t,
                sdp_ratio=self.sdp_ratio,
                noise_scale=self.noise_scale,
                noise_scale_w=self.noise_scale_w,
                length_scale=1.0 / max(0.5, float(speed)),
            )[0][0, 0]
        return audio_t

    def _convert_tensor_gpu(self, audio_tensor: Any, target_se: Any) -> tuple[int, np.ndarray]:
        import torch
        from openvoice.mel_processing import spectrogram_torch

        conv = self._ensure_converter_loaded()
        hps = conv.hps
        vc_sr = int(hps.data.sampling_rate)

        with torch.no_grad():
            y = audio_tensor.to(self.device).float().unsqueeze(0)
            if self._resampler is not None:
                y = self._resampler(y)
            y = torch.clamp(y, -1.0, 1.0)
            spec = spectrogram_torch(
                y,
                hps.data.filter_length,
                vc_sr,
                hps.data.hop_length,
                hps.data.win_length,
                center=False,
            )
            spec_len = torch.LongTensor([spec.size(-1)]).to(self.device)
            autocast_ctx = (
                torch.amp.autocast(device_type="cuda", enabled=True)
                if self._use_fp16
                else contextlib.nullcontext()
            )
            with autocast_ctx:
                out_t = conv.model.voice_conversion(
                    spec,
                    spec_len,
                    sid_src=self.source_se,
                    sid_tgt=target_se,
                    tau=self.vc_tau,
                )[0][0, 0]
        return vc_sr, out_t.detach().cpu().float().numpy()

    def split_for_streaming(self, text: str, first_clause_threshold: int = 110) -> list[str]:
        """Split text into sentences and gently break overly long initial sentences at commas."""
        pieces = self.melo_tts.split_sentences_into_pieces(text, self.melo_tts.language, quiet=True)
        out: list[str] = []
        for idx, piece in enumerate(pieces):
            p = piece.strip()
            if not p:
                continue
            if idx == 0 and len(p) > first_clause_threshold:
                clauses = _CLAUSE_SPLIT_RE.split(p)
                buf = ""
                for cl in clauses:
                    buf = f"{buf} {cl}".strip() if buf else cl
                    if len(buf) >= 42:
                        out.append(buf)
                        buf = ""
                if buf:
                    if out and len(buf) < 20:
                        out[-1] = f"{out[-1]} {buf}"
                    else:
                        out.append(buf)
            else:
                out.append(p)
        return out

    def _synthesize_chunk(self, text_piece: str, target_se: Any, speed: float) -> tuple[int, np.ndarray]:
        t0 = time.perf_counter()
        with self._lock:
            use_vc = self._should_clone(target_se)
            base_t = self._synthesize_base_tensor(text_piece, speed=speed)
            if use_vc:
                sr, raw_np = self._convert_tensor_gpu(base_t, target_se)
                mode = "cloned_22k"
            else:
                sr = self.base_sample_rate
                raw_np = base_t.detach().cpu().float().numpy()
                mode = "direct_44k"

            clean_np = postprocess_audio(raw_np, sr)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            dur_sec = max(1e-3, len(clean_np) / sr)
            self._stats["active_mode"] = mode
            self._stats["active_sample_rate"] = sr
            self._stats["last_latency_ms"] = round(elapsed_ms, 1)
            self._stats["last_rtf"] = round((elapsed_ms / 1000.0) / dur_sec, 3)
            self._stats["utterances_count"] += 1
        return sr, clean_np

    def generate(
        self,
        text: str,
        ref_audio_path: str | None = None,
        output_path: str | None = None,
        speed: float = 1.0,
        *,
        normalize: bool = True,
    ):
        """Synthesize complete speech into memory `(sample_rate, float32_array)` or `output_path`."""
        prepared = normalize_for_speech(text) if normalize else (text or "").strip()
        if not prepared:
            empty = np.zeros(0, dtype=np.float32)
            if output_path is not None:
                os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
                soundfile.write(output_path, empty, self.base_sample_rate)
                return output_path
            return self.base_sample_rate, empty

        target_se = (
            self.get_target_speaker_embedding(ref_audio_path)
            if ref_audio_path and self.clone_mode != "off"
            else None
        )
        pieces = self.split_for_streaming(prepared)
        chunks: list[np.ndarray] = []
        sr = self.base_sample_rate
        for piece in pieces:
            sr, chunk = self._synthesize_chunk(piece, target_se, speed)
            if chunk.size > 0:
                chunks.append(chunk)

        if not chunks:
            audio_out = np.zeros(0, dtype=np.float32)
        elif len(chunks) == 1:
            audio_out = chunks[0]
        else:
            gap = np.zeros(int(sr * 0.045), dtype=np.float32)
            joined: list[np.ndarray] = []
            for i, c in enumerate(chunks):
                if i > 0:
                    joined.append(gap)
                joined.append(c)
            audio_out = np.concatenate(joined)

        if output_path is None:
            return sr, audio_out
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        soundfile.write(output_path, audio_out, sr)
        return output_path

    def generate_stream(
        self,
        text: str,
        ref_audio_path: str | None = None,
        speed: float = 1.0,
        *,
        normalize: bool = True,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield `(sample_rate, float32_audio)` sentence/clause chunks for real-time streaming."""
        prepared = normalize_for_speech(text) if normalize else (text or "").strip()
        if not prepared:
            return

        target_se = (
            self.get_target_speaker_embedding(ref_audio_path)
            if ref_audio_path and self.clone_mode != "off"
            else None
        )
        for piece in self.split_for_streaming(prepared):
            sr, chunk = self._synthesize_chunk(piece, target_se, speed)
            if chunk.size > 0:
                yield sr, chunk
