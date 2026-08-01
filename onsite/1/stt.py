import os
from sarvamai import SarvamAI

client = SarvamAI(api_subscription_key=os.environ["SARVAM_API_KEY"], timeout=15.0)

def transcribe_audio(audio_path: str) -> str:
    """Convert a spoken query (WAV/MP3 file) into text for the classifier."""
    with open(audio_path, "rb") as f:
        response = client.speech_to_text.transcribe(
            file=f,
            model="saaras:v3",
            mode="transcribe",
        )
    return response.transcript