"""Bible Feed voice server: reads one Bible verse aloud with Kokoro (the same model, voices and speed as the app's
recorded stories) and returns AAC audio plus word timings.

GET /verse/<TRANSLATION>/<BOOK>/<chapter>/<verse>   header X-Key: <VOICE_KEY>
  200 application/octet-stream: 4-byte big-endian length N, then N bytes of JSON word timings
      {"voice", "words": [{"w", "s", "e"}]} (ms), then the AAC audio (m4a). One body, not a header: a long verse's
      timings are several KB, more than some proxies allow in a header.
  404 no such verse (or an empty one), 401 wrong key
GET /make/<TRANSLATION>/<BOOK>/<chapter>/<verse>    header X-Key: <VOICE_KEY>   (Cloud Run, on a tap in the app)
  reads the verse and uploads <...>.m4a and <...>.json straight to R2 (bucket bible-feed-audio, key bible/TR/BOOK/ch/v),
  then answers 200 {"made": true|false, "ms": ...} (false = it was already there). 404 no such verse.
  Needs R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY.
GET /make/content/<lang>/<id>                       header X-Key: <VOICE_KEY>   (a story slide or feed post)
  same for the app's narrated content (en, es, pt): reads the text of item <id> from content/<lang>.json.gz (exported
  from the app by test/narration_texts_test.dart) into R2 key content/<lang>/<id>. 404 unknown item.
GET /health  -> "ok" (also wakes the server)

The text comes from the app's own Bible files (bibles/*.json.gz), so the words and their count match the Bible tab
exactly: timings has one entry per item of verse.split(' '). Only the Cloudflare Worker in front calls this server
(trybiblefeed.com/audio/bible/...); it stores every result in R2, so each verse is generated once.
Run: VOICE_KEY=... python app.py   (port $PORT, default 7860)
"""
import gzip
import importlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import onnxruntime as rt
import phonemizer
import soundfile as sf
from kokoro_onnx import Kokoro
from phonemizer.backend import EspeakBackend
from phonemizer.separator import default_separator

# Kokoro calls phonemizer.phonemize() on every create(), and each call builds a new espeak backend (a fresh copy of the
# espeak-ng library, never unloaded): +4 MB and 0.43 s per call (measured 2026-12-06 for narrate.py). One backend per
# language, reused: flat memory, 0.01 s a call, the same phonemes. Same arguments and path as phonemizer.phonemize().
_PH, _BACKENDS = importlib.import_module("phonemizer.phonemize"), {}


def _phonemize_one_backend(text, language="en-us", preserve_punctuation=False, with_stress=False):
    key = (language, preserve_punctuation, with_stress)
    if key not in _BACKENDS:
        _BACKENDS[key] = EspeakBackend(language, preserve_punctuation=preserve_punctuation, with_stress=with_stress)
    return _PH._phonemize(_BACKENDS[key], text, default_separator, False, 1, False, False)


phonemizer.phonemize = _phonemize_one_backend  # kokoro_onnx.tokenizer calls phonemizer.phonemize(...)

HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("MODELS", HERE / "models"))
KEY = os.environ.get("VOICE_KEY", "")
MODEL_FILE = os.environ.get("MODEL_FILE", "kokoro-v1.0.onnx")  # Cloud Run: kokoro-v1.0.int8.onnx (2.5x faster on CPU)
SPEED = 0.92  # as narrate.py: slightly slow, calm
BITRATE = "32k"  # AAC-LC, mono 24 kHz speech: all 6 Bibles (~8 GB) fit in R2's free 10 GB
VOICES = {"en": ("am_michael", "en-us"), "es": ("em_alex", "es"), "pt": ("pm_alex", "pt-br")}

MAX_GB = 6.0  # safety net for a long-running server: rebuild the model past this much memory


def make_kokoro():
    # No onnxruntime memory arena (harmless; the real leak was phonemizer, above).
    so = rt.SessionOptions()
    # Threads for the model: 0 = one per CPU the machine reports. In a container limited to 1-2 vCPUs the machine
    # reports the whole host, and that many threads fighting over 1 vCPU is ~10x slower: Cloud Run sets ORT_THREADS.
    so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "0"))
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    session = rt.InferenceSession(str(MODELS / MODEL_FILE), sess_options=so, providers=["CPUExecutionProvider"])
    return Kokoro.from_session(session, str(MODELS / "voices-v1.0.bin"))


def rss_gb() -> float:
    try:
        return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except OSError:
        return 0.0  # not Linux: no check


kokoro = make_kokoro()
lock = threading.Lock()  # one generation at a time: they share the CPU anyway
make_lock = threading.Lock()

BIBLES = {}
for f in sorted((HERE / "bibles").glob("*.json.gz")):
    d = json.load(gzip.open(f))
    BIBLES[d["id"]] = (d["lang"], {b["c"]: b["ch"] for b in d["books"]})

# The app's narrated story slides and feed posts, {lang: {id: text}}: only these texts are ever read for content.
CONTENT = {f.name.split(".")[0]: json.load(gzip.open(f)) for f in sorted((HERE / "content").glob("*.json.gz"))}


def spoken(text: str) -> str:
    """What the voice reads: the verse without editorial marks."""
    t = text.replace("¶", " ").replace("[", "").replace("]", "")
    # Words in capitals ("JUDAS," / "EN el principio" drop caps, "LORD") are read as words, not spelled out.
    t = re.sub(r"\b[^\W\d_]{2,}\b", lambda m: m[0].capitalize() if m[0].isupper() else m[0], t)
    return re.sub(r"\s+", " ", t).strip()


def trim(a, sr, thr=0.01):
    idx = np.where(np.abs(a) > thr)[0]
    return a if len(idx) == 0 else a[max(0, idx[0] - int(0.03 * sr)): idx[-1] + int(0.05 * sr)]


def weights(tokens: list[str]) -> list[float]:
    """Relative speaking length of each token: its letters (vowel groups count double), plus a pause after
    clause punctuation. Cheap on purpose: the highlight only needs to be close, the audio is exact."""
    out = []
    for w in tokens:
        clean = re.sub(r"[^\w'’]", "", w)
        if not clean:
            out.append(0.0)
            continue
        syll = len(re.findall(r"[aeiouyáéíóúü]+", clean.lower())) or 1
        pause = 6 if re.search(r"[.!?;:]['’\"”)]*$", w) else 3 if re.search(r",['’\"”)]*$", w) else 0
        out.append(len(clean) + 2 * syll + pause)
    return out


def verse(tr: str, book: str, ch: int, v: int):
    """(audio m4a bytes, timings dict) or None when the verse does not exist or is empty."""
    lang, books = BIBLES[tr]
    try:
        text = books[book][ch - 1][v - 1]
    except (KeyError, IndexError):
        return None
    if not text.strip() or ch < 1 or v < 1:
        return None
    return speak(text, lang)


def speak(text: str, lang: str):
    """(audio m4a bytes, timings dict) for text in lang: one timing per item of text.split(' '), like the app's words."""
    voice, espeak = VOICES[lang]
    global kokoro
    with lock:
        if rss_gb() > MAX_GB:
            print(f"MEMORY {rss_gb():.1f} GB: rebuilding the model", flush=True)
            kokoro = None
            kokoro = make_kokoro()
        a, sr = kokoro.create(spoken(text), voice=voice, speed=SPEED, lang=espeak)
        a = trim(a, sr)
        tokens = text.split(" ")
        ws = weights(tokens)
    dur = len(a) / sr * 1000
    total = sum(ws) or 1.0
    words, t = [], 0.0
    for w, x in zip(tokens, ws):
        L = dur * x / total
        words.append({"w": w, "s": round(t), "e": round(t + L)})
        t += L
    with tempfile.TemporaryDirectory() as tmp:
        wav, m4a = Path(tmp) / "v.wav", Path(tmp) / "v.m4a"
        sf.write(wav, a, sr)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "aac", "-b:a", BITRATE,
                        "-movflags", "+faststart", str(m4a)], check=True)
        audio = m4a.read_bytes()
    return audio, {"voice": voice, "words": words}


PATH = re.compile(r"^/(verse|make)/([A-Z0-9]+)/([1-3A-Z]{3})/(\d{1,3})/(\d{1,3})$")
CONTENT_PATH = re.compile(r"^/make/content/([a-z]{2})/([a-z0-9_]+)$")
_r2 = None


def r2():
    global _r2
    if _r2 is None:
        import boto3  # only the /make route needs it
        _r2 = boto3.client("s3", endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
                           aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                           aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"], region_name="auto")
    return _r2


def stored(key: str) -> bool:
    try:
        r2().head_object(Bucket="bible-feed-audio", Key=key)
        return True
    except Exception:
        return False


def make(tr: str, book: str, ch: int, v: int):
    """Reads the verse into R2 unless both files are there already. True made, False already there, None no such verse."""
    return make_at(f"bible/{tr}/{book}/{ch}/{v}", lambda: verse(tr, book, ch, v))


def make_at(base: str, produce):
    """Uploads produce() (audio, timings) to R2 as base.m4a + base.json unless both are there already.
    True made, False already there, None when produce() has nothing to read."""
    if stored(base + ".json") and stored(base + ".m4a"):
        return False
    t0 = time.time()
    r = produce()
    if r is None:
        return None
    audio, timings = r
    t1 = time.time()
    j = json.dumps(timings, ensure_ascii=False, separators=(",", ":")).encode()
    r2().put_object(Bucket="bible-feed-audio", Key=base + ".m4a", Body=audio, ContentType="audio/mp4")
    r2().put_object(Bucket="bible-feed-audio", Key=base + ".json", Body=j, ContentType="application/json; charset=utf-8")
    print(f"  read {t1 - t0:.1f}s ({timings['words'][-1]['e'] / 1000:.1f}s audio), upload {time.time() - t1:.1f}s, "
          f"{len(audio) // 1024} KB", flush=True)
    return True


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body=b"", ctype="text/plain", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/health"):
            return self._send(200, b"ok")
        c = CONTENT_PATH.match(self.path)
        if c:
            text = CONTENT.get(c[1], {}).get(c[2])
            if not text or c[1] not in VOICES:
                return self._send(404, b"not found")
            if KEY and self.headers.get("X-Key") != KEY:
                return self._send(401, b"unauthorized")
            t0 = time.time()
            with make_lock:
                made = make_at(f"content/{c[1]}/{c[2]}", lambda: speak(text, c[1]))
            ms = round((time.time() - t0) * 1000)
            print(f"MAKE content {c[1]} {c[2]} made={made} in {ms} ms", flush=True)
            return self._send(200, json.dumps({"made": made, "ms": ms}).encode(), "application/json")
        m = PATH.match(self.path)
        if not m or m[2] not in BIBLES:
            return self._send(404, b"not found")
        if KEY and self.headers.get("X-Key") != KEY:
            return self._send(401, b"unauthorized")
        t0 = time.time()
        if m[1] == "make":
            with make_lock:  # one at a time: a second request for the same verse then finds it stored
                made = make(m[2], m[3], int(m[4]), int(m[5]))
            if made is None:
                return self._send(404, b"no such verse")
            ms = round((time.time() - t0) * 1000)
            print(f"MAKE {m[2]} {m[3]} {m[4]}:{m[5]} made={made} in {ms} ms", flush=True)
            return self._send(200, json.dumps({"made": made, "ms": ms}).encode(), "application/json")
        r = verse(m[2], m[3], int(m[4]), int(m[5]))
        if r is None:
            return self._send(404, b"no such verse")
        audio, timings = r
        j = json.dumps(timings, ensure_ascii=False, separators=(",", ":")).encode()
        print(f"VERSE {m[2]} {m[3]} {m[4]}:{m[5]} {timings['words'][-1]['e'] / 1000:.1f}s audio in {time.time() - t0:.1f}s",
              flush=True)
        self._send(200, len(j).to_bytes(4, "big") + j + audio, "application/octet-stream")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    try:
        info = open("/proc/cpuinfo").read()
        quota = re.search(r"model name\s*:\s*(.*)", info)[1] + " " + " ".join(
            f for f in ("avx2", "avx512f", "avx512_vnni", "avx_vnni") if f in info.split())
    except (OSError, TypeError):
        quota = "?"
    print(f"voice server on :{port}, bibles {sorted(BIBLES)}, content {[(k, len(v)) for k, v in CONTENT.items()]}, model {MODEL_FILE}, cpu_count {os.cpu_count()}, "
          f"cpu {quota}, ORT_THREADS {os.environ.get('ORT_THREADS', '0')}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
