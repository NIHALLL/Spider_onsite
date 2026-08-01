"""
sarvam_test.py — standalone sanity check for Sarvam TTS + STT.
Run this ALONE before touching your pipeline.

Setup:
    pip install -U sarvamai
    export SARVAM_API_KEY="your_new_key_here"   # rotate the old one first
    python3 sarvam_test.py
"""

import os
import sys
from sarvamai import SarvamAI
from sarvamai.play import save
from sarvamai.core.api_error import ApiError
import httpx

# --- 0. Check the key is actually set before doing anything else ---
api_key = os.environ.get("SARVAM_API_KEY")
if not api_key:
    print("ERROR: SARVAM_API_KEY is not set in this shell.")
    print("Run: export SARVAM_API_KEY=\"your_key_here\"")
    print("Then re-run this script in the SAME terminal session.")
    sys.exit(1)

print(f"Key found, starts with: {api_key[:8]}...")

# --- 1. Build the client with an explicit short timeout ---
# Without this, a network stall (proxy/VPN/firewall) hangs forever with no error.
# 15 seconds is generous for a single short TTS/STT call.
client = SarvamAI(
    api_subscription_key=api_key,
    timeout=15.0,
)

# --- 2. TTS check ---
print("\n[1/2] Testing TTS (text_to_speech.convert)...")
try:
    tts_response = client.text_to_speech.convert(
        text="How do I apply for admission at IGNOU?",
        target_language_code="en-IN",
        model="bulbul:v3",
        speaker="anand",
    )
    save(tts_response, "test_output.wav")
    print("TTS OK — wrote test_output.wav")
except httpx.TimeoutException:
    print("TTS TIMED OUT after 15s. This is a network issue (VPN/proxy/firewall blocking")
    print("outbound HTTPS to Sarvam), not a code bug. Try: disable VPN, try mobile hotspot,")
    print("or check if your network blocks non-standard outbound domains.")
    sys.exit(1)
except ApiError as e:
    print(f"TTS API ERROR — status {e.status_code}: {e.body}")
    if e.status_code == 403:
        print("403 = bad/revoked API key. Double check you exported the NEW key.")
    elif e.status_code == 429:
        print("429 = rate limited. Wait a bit and retry, or check dashboard.sarvam.ai for quota.")
    sys.exit(1)
except Exception as e:
    print(f"TTS FAILED — unexpected error: {type(e).__name__}: {e}")
    sys.exit(1)

# --- 3. STT check (round-trip using the WAV we just generated) ---
print("\n[2/2] Testing STT (speech_to_text.transcribe)...")
try:
    with open("test_output.wav", "rb") as f:
        stt_response = client.speech_to_text.transcribe(
            file=f,
            model="saaras:v3",
            mode="transcribe",
        )
    print(f"STT OK — transcript: \"{stt_response.transcript}\"")
except httpx.TimeoutException:
    print("STT TIMED OUT after 15s. Same network issue as above, not a code bug.")
    sys.exit(1)
except ApiError as e:
    print(f"STT API ERROR — status {e.status_code}: {e.body}")
    sys.exit(1)
except Exception as e:
    print(f"STT FAILED — unexpected error: {type(e).__name__}: {e}")
    sys.exit(1)

print("\nBoth TTS and STT working. You're clear to wire these into your pipeline.")