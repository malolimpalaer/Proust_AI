# Proust AI

A local, voice-enabled Marcel Proust character AI. You speak or type; the model answers in Proust's style, streams the reply to a browser UI, speaks it with a cloned voice, and remembers facts between conversations.

```text
microphone / text
      │
      ▼
faster-whisper (speech → text)  ──►  Gemma 2 9B + LoRA Proust (v4)  ──►  XTTS-v2 voice  ──►  audio + subtitles
```

Everything runs locally on the GPU (built on an RTX 3060); no cloud API is required.

## Model

The active model in `models/proust-model-v4/` is a LoRA adapter (`r=16`, `lora_alpha=16`) trained on top of:

- Base model: `unsloth/gemma-2-9b-it-bnb-4bit` (4-bit quantized Gemma 2 9B Instruct)
- Adapter: `adapter_model.safetensors` (about 206 MB, stored with **Git LFS**)
- Tokenizer and chat template are included alongside the adapter.

The app loads this folder via the `PROUST_MODEL_DIR` setting (default `models/proust-model-v4`). Older model versions and training checkpoints are kept locally but are not part of the repository.

After cloning, pull the LFS file:

```powershell
git lfs install
git lfs pull
```

## Repository layout

```text
Proust_AI/
├─ app/                    FastAPI brain server, model engine, memory, voice bridge
│  ├─ voice_server.py      main API + web server (port 8000)
│  ├─ proust_engine.py     model loading, persona and streaming
│  ├─ memory.py            per-conversation persistent memory (JSON)
│  └─ server.py, chat.py   older text-only entry points / utilities
├─ web/                    browser UI (voice.html, index.html)
├─ models/proust-model-v4/ active LoRA adapter, tokenizer and config
├─ training/               training scripts and datasets (JSONL/TXT), ~75 MB
├─ assets/                 Proust portraits and depth asset
├─ tests/                  timing, STT, memory and API test scripts
├─ tools/                  helper scripts
├─ Demarrer_Proust.bat     one-click launcher (French, Windows)
├─ Arreter_Proust.bat      stop the local servers
├─ Lire_moi.md             original French documentation
└─ requirements.txt        core Python dependencies
```

## Setup

The `.venv/` environment is intentionally excluded. Create one and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Install the CUDA build of PyTorch appropriate for your GPU first if needed.
pip install -r requirements.txt
```

The main stack used to build this project was Unsloth `2026.11.4`, PyTorch `2.11.0+cu128`, Transformers `5.17.0`, PEFT `0.21.3`, bitsandbytes `0.50.2`, FastAPI `0.165.0`, Uvicorn `0.54.0` and faster-whisper `1.2.1`.

### Voice companion

The speech output is a separate service, **Proust_Voice** (XTTS-v2, port 5002). It is intentionally kept in its own environment because it needs older `transformers`/`torch` versions than the brain. `Demarrer_Proust.bat` expects:

- Brain: `C:\AI\Proust_AI\app\voice_server.py`
- Voice: `C:\AI\Proust_Voice\app\tts_server.py`
- Reference voice: `C:\AI\Proust_Voice\voices\proust_reference_10s.wav`

If your checkout lives elsewhere, either update the paths in the `.bat` files or start the services manually. The brain server and UI are still useful without the voice service (the UI falls back to browser speech where available).

## Run

On Windows, with both environments in place:

```powershell
.\Demarrer_Proust.bat
```

Or run the brain server directly:

```powershell
cd app
..\.venv\Scripts\python.exe voice_server.py
```

Then open <http://127.0.0.1:8000>. Use the microphone button (or Space) to talk, or type at the bottom. Stop with `Arreter_Proust.bat` or close the server windows.

Useful environment variables: `PROUST_PORT` (8000), `TTS_PORT` (5002), `TTS_URL`, `PROUST_MODEL_DIR`, `PROUST_VOICE_REF`, `PROUST_OPEN_BROWSER`, `WHISPER_MODEL`, `WHISPER_DEVICE`, `PROUST_MAX_SEQ`. See [Lire_moi.md](Lire_moi.md) for the full French guide.

## Training

`training/` contains the dataset-building scripts and JSONL datasets, including `proust_final_train_fixed.jsonl` used by `training/train.py`:

```powershell
cd training
..\.venv\Scripts\python.exe train.py
```

The script fine-tunes `unsloth/gemma-2-9b-it` with LoRA and writes `proust_lora/`. Adjust the base model/quantization in `train.py` if you want to reproduce the 4-bit adapter exactly.

## Privacy and repository hygiene

- `.venv/`, `archive/`, `logs/`, `tmp/`, conversation sessions (`data/sessions/`) and training checkpoints are excluded from git.
- `data/sessions/` holds personal conversation memory and must stay local.
- The model adapter is stored through Git LFS; the rest of the repository is plain Git.

## Credits and licensing

- Base model: Gemma 2 by Google, accessed through Unsloth's 4-bit build; use is subject to the Gemma Terms of Use.
- Voice reference: recording of Jean-Pierre Baillot reading Proust (LibriVox / Littérature Audio, CC BY 4.0), used by the companion Proust_Voice service.
- Character/persona: Marcel Proust. This is a fan-made local AI project; add a license of your choice before redistributing code or model weights publicly.
