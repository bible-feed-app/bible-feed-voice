"""Read one slice of one Bible translation aloud with Kokoro and upload it to Cloudflare R2, where trybiblefeed.com
serves it to the app: bible/<TRANSLATION>/<BOOK>/<chapter>/<verse>.m4a + .json (word timings, one per item of
verse.split(' '), like the app's Bible tab). Runs on GitHub Actions (.github/workflows/generate.yml), 60 slices per
translation in parallel; also runs anywhere with the same env.

Usage: python gen.py <TRANSLATION> <slice> <slices>
Env: R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY (bucket bible-feed-audio); BOOKS (optional, e.g. "JOH,PSA":
only those books, to make the most-read ones first).
Prints one line per chapter. Verses already in the bucket are skipped, so a rerun only makes what is missing.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import boto3

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also under python -I
import app  # noqa: E402  Kokoro, voices, speed and the Bible texts, shared with the voice server

BUCKET = "bible-feed-audio"
tr, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s3 = boto3.client(
    "s3",
    endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
    aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
    region_name="auto",
)

# Every chapter with its non-empty verses, in Bible order; slice <part> of <parts> by verse count.
lang, books = app.BIBLES[tr]
only = {b.strip() for b in os.environ.get("BOOKS", "").split(",") if b.strip()}
chapters = [(b, ci, [vi for vi, t in enumerate(ch, 1) if t.strip()]) for b, chs in books.items()
            for ci, ch in enumerate(chs, 1) if not only or b in only]
total = sum(len(v) for _, _, v in chapters)
mine, before = [], 0
for c in chapters:
    if before * parts // total == part:
        mine.append(c)
    before += len(c[2])
print(f"START {tr} slice {part}/{parts}: {len(mine)} chapters, {sum(len(v) for _, _, v in mine)} verses", flush=True)


def existing(prefix):
    keys, token = set(), None
    while True:
        r = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix, **({"ContinuationToken": token} if token else {}))
        keys |= {o["Key"] for o in r.get("Contents", [])}
        if not r.get("IsTruncated"):
            return keys
        token = r["NextContinuationToken"]


def upload(key, body, ctype):
    for attempt in range(5):
        try:
            return s3.put_object(Bucket=BUCKET, Key=key, Body=body, ContentType=ctype)
        except Exception as e:  # network hiccup: retry
            if attempt == 4:
                raise
            print(f"RETRY {key} {e}", flush=True)
            time.sleep(2 ** attempt)


pool = ThreadPoolExecutor(4)
t_all, made, skipped = time.time(), 0, 0
for book, ch, verses in mine:
    t0, audio_s = time.time(), 0.0
    prefix = f"bible/{tr}/{book}/{ch}/"
    have = existing(prefix)
    futures = []
    for v in verses:
        if f"{prefix}{v}.json" in have and f"{prefix}{v}.m4a" in have:
            skipped += 1
            continue
        r = app.verse(tr, book, ch, v)
        if r is None:
            continue
        audio, timings = r
        audio_s += timings["words"][-1]["e"] / 1000 if timings["words"] else 0
        # audio first: the app asks for the .json first, so a verse counts as present only once both exist
        futures.append(pool.submit(upload, f"{prefix}{v}.m4a", audio, "audio/mp4"))
        futures.append(pool.submit(upload, f"{prefix}{v}.json",
                                   json.dumps(timings, ensure_ascii=False, separators=(",", ":")).encode(),
                                   "application/json; charset=utf-8"))
        made += 1
    for f in futures:
        f.result()
    print(f"CHAPTER {tr} {book} {ch}: {len(verses)} verses, {audio_s:.0f}s audio in {time.time() - t0:.0f}s", flush=True)
print(f"DONE {tr} slice {part}/{parts}: {made} made, {skipped} already there, {time.time() - t_all:.0f}s", flush=True)
