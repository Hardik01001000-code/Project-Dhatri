import os
import sys

# Ensure UTF-8 output on Windows console if possible
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

instructions = """
======================================================================
         DHATRI WAKE WORD GENERATION & RETRAINING GUIDE
======================================================================

WHY "DHATRI" BARELY WORKS RIGHT NOW:
-------------------------------------
1. When you train a model in OpenWakeWord using the raw word "dhatri", the
   underlying Text-to-Speech engine (Piper TTS with an American English voice)
   reads the letters literally as:
      /d-ae-t-r-ee/ -> "DAT-ree" (rhymes with "battery", flat 'a' like in "cat")
2. When you pronounce "Dhatri" naturally (DHA-tri or DHAA-tree),
   the acoustic spectrum and formants do not match what the AI learned.
3. As a result, the model produces low confidence scores (0.05 - 0.20) and fails
   to cross the detection threshold.

HOW TO GET NEAR 100% SUCCESS RATE WITHOUT CHANGING THE NAME:
------------------------------------------------------------

METHOD 1: RECORD + LOCAL FINE-TUNING (100% OFFLINE)
-----------------------------------------------------------
Step 1: Record clean voice samples & hard negatives:
   Run the helper script on your PC:
      python listen_microservice/record_samples.py
   This keeps one stream open (eliminating startup pops), removes DC offset,
   and records positives + personal negative speech in:
      listen_microservice/user_samples/

Step 2: Run local fine-tuning with validation gating:
      python listen_microservice/train_local.py

Step 3 (Optional): Train a full Colab base model for even wider generalization:
   https://colab.research.google.com/github/dscripka/openWakeWord/blob/main/notebooks/automatic_model_training.ipynb
   Use phonetic spellings ("dhaatri", "dhaa tree", "dhahtri", "dhatri"),
   upload listen_microservice/user_samples/ positive clips, and place the
   exported model at:
   {target_onnx}

-----------------------------------------------------------
METHOD 2: PICOVOICE PORCUPINE (INSTANT 99.5%+ ACCURACY)
-----------------------------------------------------------
If you want industrial-grade accuracy without running Colab training:
1. Go to https://console.picovoice.ai/ (Free tier for personal use).
2. Enter "Dhatri". Click "Custom Pronunciation" to set exact phonemes
   (e.g., D HH AA T R IY).
3. Test audio preview until it matches your voice.
4. Download the `Dhatri_windows.ppn` model file.
5. In Python: `pip install pvporcupine` and plug it into listen_microservice.

-----------------------------------------------------------
DIAGNOSTICS & TUNING:
-----------------------------------------------------------
Test your current microphone and model confidence in real-time by running:
   python listen_microservice/calibrate_wakeword.py
======================================================================
"""

target_onnx = os.path.abspath(os.path.join(os.path.dirname(__file__), 'models', 'dhatri.onnx'))
print(instructions.format(target_onnx=target_onnx))
