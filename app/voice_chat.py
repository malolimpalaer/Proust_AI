from TTS.api import TTS

tts = TTS(
    "tts_models/multilingual/multi-dataset/xtts_v2"
)

tts.tts_to_file(
    text="Bonjour. Je suis Marcel Proust. Comment allez-vous aujourd'hui ?",
    language="fr",
    file_path="proust.wav"
)
