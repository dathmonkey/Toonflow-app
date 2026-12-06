"""Local IndexTTS2 voice service for Toonflow's localComfyUI provider.

Run from the IndexTTS2 folder so its environment and checkpoints are used:
  cd C:\\Projects\\IndexTTS2
  uv run --no-sync python C:\\Projects\\Toonflow\\localProviders\\indexTtsServer.py

POST /tts  JSON {"text": str, "voice": str (sample name such as "voice_02"), "reference": base64 audio (optional,
overrides voice), "referenceType": its MIME type, "emotion": str (optional), "emotionStrength": float 0-1 (optional)}
-> audio/wav
GET  /voices  ->  JSON list of sample voice names
"""
import base64
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from indextts.infer_v2 import IndexTTS2

root = Path.cwd()
examples = root / "examples"
port = int(os.environ.get("INDEXTTS_PORT", "7861"))
tts = IndexTTS2(cfg_path=str(root / "checkpoints/config.yaml"), model_dir=str(root / "checkpoints"), use_fp16=True)
# ACT: the model is not thread-safe, so requests run one at a time; parallel voices would need several workers.
lock = threading.Lock()


def voiceNames():
    return sorted(path.stem for path in examples.glob("voice_*.wav"))


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, contentType="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", contentType)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def fail(self, status, message):
        self.send(status, json.dumps({"error": message}).encode())

    def do_GET(self):
        if self.path != "/voices":
            return self.fail(404, "Not found")
        self.send(200, json.dumps(voiceNames()).encode())

    def do_POST(self):
        if self.path != "/tts":
            return self.fail(404, "Not found")
        try:
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            return self.fail(400, "Request body must be JSON")
        text = str(request.get("text") or "").strip()
        if not text:
            return self.fail(400, "Text is required")
        voice = str(request.get("voice") or "voice_02")
        if not request.get("reference") and voice not in voiceNames():
            return self.fail(400, f"Unknown voice: {voice}")
        emotion = str(request.get("emotion") or "").strip()
        strength = float(request.get("emotionStrength") or 0.6)
        if not 0 <= strength <= 1:
            return self.fail(400, "Emotion strength must be between 0 and 1")

        with tempfile.TemporaryDirectory() as folder:
            speaker = str(examples / f"{voice}.wav")
            if request.get("reference"):
                extension = {"audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/flac": ".flac", "audio/ogg": ".ogg",
                             "audio/mp4": ".m4a", "audio/x-m4a": ".m4a"}.get(str(request.get("referenceType", "")).lower(), ".wav")
                speaker = os.path.join(folder, "reference" + extension)
                Path(speaker).write_bytes(base64.b64decode(request["reference"]))
            output = os.path.join(folder, "speech.wav")
            try:
                with lock:
                    tts.infer(spk_audio_prompt=speaker, text=text, output_path=output,
                              emo_text=emotion or None, use_emo_text=bool(emotion), emo_alpha=strength)
            except Exception as error:  # report model failures to Toonflow instead of dropping the connection
                return self.fail(500, f"IndexTTS2 failed: {error}")
            self.send(200, Path(output).read_bytes(), "audio/wav")


print(f"IndexTTS2 voice service on http://127.0.0.1:{port}", flush=True)
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
