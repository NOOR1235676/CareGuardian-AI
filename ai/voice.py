"""
Voice pipeline: microphone / WAV -> Whisper transcript -> intent.

Uses faster-whisper (an optimised Whisper implementation that runs well
on a laptop CPU). The model downloads automatically the first time it
is loaded (internet needed once), then runs offline.

Quick test from the project root:
    python -m ai.voice                 # record 4 s from the mic
    python -m ai.voice clip.wav        # transcribe a file
"""
import sys
import time
import wave

import numpy as np

from ai.intent import IntentMatcher

SAMPLE_RATE = 16000


def load_wav(path):
    """Read a 16-bit PCM WAV file as float32 mono at 16 kHz."""
    with wave.open(path, "rb") as w:
        rate = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("Only 16-bit PCM WAV files are supported")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    audio /= 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        # simple linear resampling (good enough for speech)
        n = int(len(audio) * SAMPLE_RATE / rate)
        audio = np.interp(np.linspace(0, len(audio), n, endpoint=False),
                          np.arange(len(audio)), audio).astype(np.float32)
    return audio


def save_wav(path, audio):
    data = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(data.tobytes())


def record(seconds=4.0):
    """Record from the default microphone. Returns float32 audio."""
    import sounddevice as sd            # imported here: optional package
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                   channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]


def listen_utterances(on_utterance, stop_event, start_rms=0.02,
                      silence_s=0.6, max_s=5.0, min_s=0.4, device=None):
    """Continuously listen to the microphone and call
    on_utterance(audio, t_end) for every spoken phrase.

    A phrase starts when the loudness goes above start_rms and ends after
    `silence_s` of quiet (or after max_s). t_end = time speech ended, used
    to measure the end-of-speech -> LED latency (NFR-02).
    """
    import sounddevice as sd
    block = int(0.1 * SAMPLE_RATE)
    buf, speaking, quiet_for = [], False, 0.0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=block, device=device) as stream:
        while not stop_event.is_set():
            data, _ = stream.read(block)
            chunk = data[:, 0].copy()
            rms = float(np.sqrt(np.mean(np.square(chunk))))
            if not speaking:
                if rms >= start_rms:
                    speaking, buf, quiet_for = True, [chunk], 0.0
                continue
            buf.append(chunk)
            quiet_for = quiet_for + 0.1 if rms < start_rms * 0.6 else 0.0
            length = len(buf) * 0.1
            if quiet_for >= silence_s or length >= max_s:
                speaking = False
                if length - quiet_for >= min_s:
                    on_utterance(np.concatenate(buf), time.time() - quiet_for)


class VoiceRecognizer:
    def __init__(self, model_size="base", compute_type="int8",
                 language=None, intent_threshold=0.75):
        self.model_size = model_size
        self.compute_type = compute_type
        self.language = language
        self.intent_threshold = intent_threshold
        self.matcher = IntentMatcher()
        self._model = None

    @property
    def loaded(self):
        return self._model is not None

    def load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_size, device="cpu",
                                       compute_type=self.compute_type)
        return self

    def transcribe(self, audio):
        """audio: float32 array at 16 kHz, or a WAV file path."""
        self.load()
        if isinstance(audio, str):
            audio = load_wav(audio)
        t0 = time.time()
        segments, info = self._model.transcribe(
            audio, language=self.language, beam_size=1,
            vad_filter=True, condition_on_previous_text=False)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        latency_ms = int((time.time() - t0) * 1000)
        return {
            "transcript": text,
            "language": info.language,
            "language_probability": round(info.language_probability, 2),
            "latency_ms": latency_ms,
        }

    def infer(self, audio):
        """Transcribe and classify. Output format of POST /infer/voice."""
        res = self.transcribe(audio)
        intent, score = self.matcher.match(res["transcript"],
                                           self.intent_threshold)
        return {
            "transcript": res["transcript"],
            "language": res["language"],
            "intent": intent,
            "confidence": score,
            "latency_ms": res["latency_ms"],
        }

    def audio_ok(self, audio, min_rms=0.005):
        """False for silence / a muted microphone."""
        if audio is None or len(audio) == 0:
            return False
        return float(np.sqrt(np.mean(np.square(audio)))) >= min_rms


if __name__ == "__main__":
    vr = VoiceRecognizer()
    print("Loading Whisper model (first time downloads it)...")
    vr.load()
    if len(sys.argv) > 1:
        print(vr.infer(sys.argv[1]))
    else:
        print("Speak now (4 s)...")
        a = record(4.0)
        if not vr.audio_ok(a):
            print("No sound detected - check the microphone.")
        else:
            print(vr.infer(a))
