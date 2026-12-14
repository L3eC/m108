"""Build phrase-segmentation stimuli.

Sources
  - Essen Folksong Collection (monophonic), read through MTCFeatures. Phrase ends come
    from the collectors' phrase markings ({ } in the .krn files).
  - Two Bach chorales (four-part harmony), drawn at random from the music21-corpus chorales
    that meet the criteria in chorale_candidates(). Phrase ends are
    Bach's fermatas in the soprano.

For each piece, renders three MP4 videos (audio + a big on-screen counter):
  original  - the real rhythm (for checking / optional control condition)
  flat      - every note/chord a quarter note, every rest a single quarter rest
  norest    - every note/chord a quarter note, rests removed (pure pitch sequence)
For chorales, one "note" = one chord slice (a new slice starts whenever any voice moves).

Also writes stimuli/stimuli.json (ground-truth phrase-end numbers, 1-based, matching the
counter) and stimuli/scores.html (sheet music of every original with phrase markings).

Usage:  .venv/bin/python prepare_stimuli.py [--n 10] [--seed 7] [--bpm 100]
"""
from fractions import Fraction
import argparse, html, json, random, subprocess, wave, shutil, tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
import verovio
from MTCFeatures import MTCFeatureLoader

ROOT = Path(__file__).parent
SR = 44100
OUT = ROOT / "stimuli"
ESSEN_KERN = ROOT / "data" / "essen"  # git clone https://github.com/ccarh/essen-folksong-collection data/essen
ESSEN_GITHUB = "https://github.com/ccarh/essen-folksong-collection/blob/main/"
M21_GITHUB = "https://github.com/cuthbertLab/music21/blob/master/music21/corpus/"
N_CHORALES = 2
CHORALE_SCAN = 121  # how many corpus chorales to scan for candidates
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1280, 720


# ---------- data: each piece = slices (what the counter counts) + orig_notes (real audio) ----------
def essen_piece(s):
    f = s["features"]
    dur = [float(d) for d in f["duration"]]
    rest = [float(Fraction(r)) if r else 0.0 for r in f["restduration_frac"]]
    notes, t = [], 0.0
    for p, d, r in zip(f["midipitch"], dur, rest):
        notes.append((t, d, p)); t += d + r
    kern = next(ESSEN_KERN.rglob(f"{s['id']}.krn"), None)
    return {
        "id": s["id"], "mode": f["mode"][0], "kind": "melody",
        "title": None, "source_file": str(kern) if kern else None,
        "source_url": ESSEN_GITHUB + str(kern.relative_to(ESSEN_KERN)) if kern else None,
        "slices": [{"pitches": [p], "dur": d, "rest_after": r, "phrase_end": bool(e)}
                   for p, d, r, e in zip(f["midipitch"], dur, rest, f["phrase_end"])],
        "orig_notes": notes,
    }


def select_essen(n, seed):
    ok = []
    for s in MTCFeatureLoader("ESSEN").sequences():
        m = essen_piece_light(s)
        if m:
            ok.append(s)
    rng = random.Random(seed)
    rng.shuffle(ok)
    major = [s for s in ok if s["features"]["mode"][0] == "major"]
    other = [s for s in ok if s["features"]["mode"][0] != "major"]
    pick = major[: (n + 1) // 2 + 1] + other[: n // 2]
    pick = (pick + [s for s in ok if s not in pick])[: n + 1]
    pieces = [essen_piece(s) for s in pick]
    return pieces[0], pieces[1:]  # (practice, test set)


def essen_piece_light(s):
    f = s["features"]
    L, ends = len(f["midipitch"]), sum(f["phrase_end"][:-1])
    return 24 <= L <= 48 and 3 <= ends <= 5 and min(float(d) for d in f["duration"]) >= 0.25


def chorale_candidates():
    """Chorales among the first CHORALE_SCAN in the music21 corpus with 4 voices,
    30-50 chord slices, 3-6 soprano fermatas and no rests."""
    from music21 import corpus, expressions
    found = []
    for i, sc in enumerate(corpus.chorales.Iterator(returnType="stream")):
        if i >= CHORALE_SCAN:
            break
        if len(sc.parts) != 4 or sc.flatten().getElementsByClass("Rest"):
            continue
        ferm = [n for n in sc.parts[0].flatten().notes
                if any(isinstance(e, expressions.Fermata) for e in n.expressions)]
        if 30 <= len(sc.chordify().flatten().notes) <= 50 and 3 <= len(ferm) <= 6:
            found.append(sc.metadata.corpusFilePath)
    return found


def chorale_piece(path):
    from music21 import corpus, expressions
    sc = corpus.parse(path)
    notes = []
    for part in sc.parts:
        for n in part.stripTies().flatten().notes:
            for p in n.pitches:
                notes.append((float(n.offset), float(n.quarterLength), p.midi))
    chords = list(sc.chordify().flatten().notes)
    ends = []  # offset where each soprano fermata note ends
    for n in sc.parts[0].stripTies().flatten().notes:
        if any(isinstance(e, expressions.Fermata) for e in n.expressions):
            ends.append(float(n.offset + n.quarterLength))
    slices = []
    for i, c in enumerate(chords):
        off, ql = float(c.offset), float(c.quarterLength)
        nxt = float(chords[i + 1].offset) if i + 1 < len(chords) else off + ql
        slices.append({"pitches": sorted({p.midi for p in c.pitches}), "dur": ql,
                       "rest_after": max(0.0, nxt - off - ql),
                       "phrase_end": any(off < e <= off + ql + 1e-9 for e in ends)})
    k = sc.analyze("key")
    return {"id": path.split("/")[-1].replace(".mxl", "").upper(), "mode": k.mode, "kind": "chorale",
            "title": sc.metadata.title, "source_file": path, "source_url": M21_GITHUB + path,
            "slices": slices, "orig_notes": notes}


# ---------- timelines: list of (kind, counter number, pitches, seconds) ----------
def timeline(m, version, q):
    ev = []
    for i, s in enumerate(m["slices"]):
        secs = s["dur"] * q if version == "original" else q
        ev.append(("note", i + 1, s["pitches"], secs))
        if s["rest_after"] > 0 and version != "norest":
            ev.append(("rest", i + 1, None, s["rest_after"] * q if version == "original" else q))
    return ev


# ---------- audio ----------
def tone(midi, secs):
    t = np.arange(int(secs * SR)) / SR
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    sig = sum((0.6 ** k) * np.sin(2 * np.pi * f0 * (k + 1) * t) for k in range(5))
    env = np.exp(-t * 2.5) * np.minimum(1, t / 0.005)
    env *= np.minimum(1, (secs - t) / 0.03).clip(0)  # short release, no clicks
    return 0.3 * sig * env


def click(secs):
    t = np.arange(int(secs * SR)) / SR
    return np.sin(2 * np.pi * 1000 * t) * np.exp(-t * 60) * 0.4


def render_audio(m, ev, version, countin, q, path):
    lead = countin * q
    if version == "original":  # real voice-by-voice timing, held notes are not re-struck
        total = lead + max(o + d for o, d, _ in m["orig_notes"]) * q + 1.5
        x = np.zeros(int(total * SR) + 1)
        for o, d, p in m["orig_notes"]:
            y = tone(p, d * q); s0 = int((lead + o * q) * SR)
            x[s0:s0 + len(y)] += y
    else:
        parts = []
        for kind, _, ps, secs in ev:
            parts.append(sum(tone(p, secs) for p in ps) if kind == "note" else np.zeros(int(secs * SR)))
        x = np.concatenate([np.zeros(int(lead * SR))] + parts + [np.zeros(int(1.5 * SR))])
    c = click(q)
    for k in range(countin):
        s0 = int(k * q * SR); x[s0:s0 + len(c)] += c
    x = (x / max(1e-9, np.abs(x).max()) * 0.8 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(x.tobytes())


# ---------- video ----------
def _font(size):
    for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"]:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


BIG, SMALL = _font(320), _font(40)


def frame(text, sub, color, path):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((W / 2, H / 2 - 20), text, font=BIG, fill=color, anchor="mm")
    d.text((W / 2, H - 70), sub, font=SMALL, fill="#888", anchor="mm")
    img.save(path)


def render_video(ev, version, countin, q, wav, mp4, tmp, label):
    tmp.mkdir(parents=True, exist_ok=True)
    cache, lines = {}, []

    def img(text, sub, color):
        key = (text, sub, color)
        if key not in cache:
            p = tmp / f"f{len(cache)}.png"
            frame(text, sub, color, p)
            cache[key] = p
        return cache[key]

    for k in range(countin):
        lines.append((img(str(countin - k), "get ready", "#bbb"), q))
    for kind, num, _, secs in ev:
        # in _flat the number stays black through the rest; only the checking video greys it
        color = "#ccc" if (kind == "rest" and version == "original") else "black"
        lines.append((img(str(num), label, color), secs))
    lines.append((img("end", label, "#bbb"), 1.5))

    concat = tmp / "list.txt"
    with open(concat, "w") as fh:
        for p, secs in lines:
            fh.write(f"file '{p.resolve()}'\nduration {secs:.4f}\n")
        fh.write(f"file '{lines[-1][0].resolve()}'\n")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
                    "-i", str(wav), "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", str(mp4)], check=True)
    shutil.rmtree(tmp)


# ---------- sheet music ----------
def score_svg(m):
    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": 2100, "adjustPageHeight": True, "scale": 40,
                   "footer": "none", "header": "none", "breaks": "auto"})
    if m["kind"] == "melody":
        tk.loadFile(m["source_file"])
    else:
        from music21 import corpus
        with tempfile.TemporaryDirectory() as d:
            p = corpus.parse(m["source_file"]).write("musicxml", fp=Path(d) / "x.musicxml")
            tk.loadFile(str(p))
    return "".join(tk.renderToSVG(i + 1) for i in range(tk.getPageCount()))


def write_scores_page(meta, pieces):
    out = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Stimulus scores</title>",
           "<style>body{font-family:sans-serif;max-width:1100px;margin:2em auto;padding:0 1em}"
           "section{border-top:1px solid #ccc;padding:1em 0}svg{max-width:100%;height:auto}"
           "code{background:#f3f3f3;padding:0 .3em}</style></head><body>",
           "<h1>Stimulus scores (original versions)</h1>",
           "<p>Essen melodies: the brackets above the staff are the collectors' phrase markings "
           "(<code>{</code> = phrase start, <code>}</code> = phrase end in the .krn file). "
           "Chorales: phrase ends are the fermatas. "
           "“Boundaries after” uses the same numbers as the video counter.</p>"]
    for e, m in zip(meta, pieces):
        title = html.escape(m["title"] or "")
        out.append(f"<section><h2>{e['name']}: {e['source_id']} {title} ({e['mode']})</h2>"
                   f"<p>{e['n_events']} {'chord slices' if m['kind'] == 'chorale' else 'notes'}; "
                   f"phrase boundaries after: <b>{', '.join(map(str, e['boundaries']))}</b>. "
                   f"Source: <a href='{e['source_url']}'>{e['source_url']}</a></p>{score_svg(m)}</section>")
    out.append("</body></html>")
    (OUT / "scores.html").write_text("\n".join(out), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bpm", type=float, default=100)
    a = ap.parse_args()
    q = 60.0 / a.bpm

    practice, test = select_essen(a.n, a.seed)
    cands = chorale_candidates()
    chosen = random.Random(a.seed).sample(cands, N_CHORALES)
    print(f"Chorale candidates ({len(cands)}): {cands}\nChosen at random: {chosen}\n")
    pieces = [practice] + test + [chorale_piece(p) for p in chosen]
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.mp4"):
        old.unlink()
    meta = []
    for idx, m in enumerate(pieces):
        name = "practice" if idx == 0 else f"song{idx:02d}"
        entry = {"name": name, "source_id": m["id"], "kind": m["kind"], "title": m["title"],
                 "mode": m["mode"], "n_events": len(m["slices"]),
                 # 1-based counter numbers after which a phrase ends (excluding the final one)
                 "boundaries": [i + 1 for i, s in enumerate(m["slices"][:-1]) if s["phrase_end"]],
                 "has_rests": any(s["rest_after"] > 0 for s in m["slices"]),
                 "source_url": m["source_url"], "videos": {}, "seconds": {}}
        for version in ["original", "flat", "norest"]:
            ev = timeline(m, version, q)
            wav, mp4 = OUT / f"{name}_{version}.wav", OUT / f"{name}_{version}.mp4"
            render_audio(m, ev, version, 3, q, wav)
            render_video(ev, version, 3, q, wav, mp4, OUT / f"tmp_{name}_{version}", name)
            wav.unlink()
            entry["videos"][version] = mp4.name
            entry["seconds"][version] = round(sum(e[3] for e in ev), 1)
        meta.append(entry)
        print(f"{name}: {m['id']} ({m['kind']}, {m['mode']}, {entry['n_events']} events) "
              f"boundaries after {entry['boundaries']}  music secs {entry['seconds']}")
    (OUT / "stimuli.json").write_text(json.dumps(meta, indent=2))
    write_scores_page(meta, pieces)
    print(f"\nWrote {len(meta) * 3} videos, stimuli.json and scores.html to {OUT}")


if __name__ == "__main__":
    main()
