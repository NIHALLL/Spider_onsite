import os
from sarvamai import SarvamAI
from sarvamai.play import save

client = SarvamAI(api_subscription_key=os.environ["SARVAM_API_KEY"], timeout=15.0)

def synthesize_speech(text: str, out_path: str = "response.wav", speaker: str = "anand") -> str:
    """Convert agent's text answer into a playable WAV file. Returns the file path."""
    response = client.text_to_speech.convert(
        text=text[:2500],  # bulbul:v3 hard cap per request
        target_language_code="en-IN",
        model="bulbul:v3",
        speaker=speaker,
    )
    save(response, out_path)
    return out_path