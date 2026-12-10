# Bible Feed voice

Reads the Bible aloud, verse by verse, with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0) for
the Bible Feed app: English with the `am_michael` voice, Spanish with `em_alex`, Portuguese (Brazil) with `pm_alex`, at speed 0.92. Each verse becomes an
AAC file plus word timings (for the reading highlight) in Cloudflare R2, served at
`https://trybiblefeed.com/audio/bible/<TRANSLATION>/<BOOK>/<chapter>/<verse>.(m4a|json)`.

- `gen.py`: reads one slice of a translation and uploads it (run by `.github/workflows/generate.yml`, 60 slices).
- `app.py`: the same reading as a small HTTP server (`GET /verse/<TR>/<BOOK>/<ch>/<v>`), for on-demand use.
- `bibles/`: the app's Bible texts, all public domain: KJV, WEB, Douay-Rheims (DRA), WEB Catholic (WEBC),
  Reina-Valera 1909 (RV1909), Biblia Libre Latinoamericana (BLL), Bíblia Portuguesa Mundial (BPM) and Bíblia Livre
  (BLIVRE, CC BY 3.0 BR, © 2018 Diego Santos, Mario Sérgio and Marco Teles).
