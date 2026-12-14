"""Score Google Forms responses against Essen phrase annotations.

Each form's CSV export (Responses -> Download CSV) is passed with its condition:
    .venv/bin/python analyze.py flat=responses_flat.csv norest=responses_norest.csv

The form's answer questions must have titles that start with the song name, e.g.
"song01 - phrase endings". Answers are comma-separated note numbers, e.g. "8, 16, 23".

Outputs per-song / per-condition precision, recall, F1 (+/-TOL notes) vs. a chance
baseline, and writes results/agreement.csv (how many listeners marked each note).
"""
import csv, json, random, re, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

TOL = 1
ROOT = Path(__file__).parent
STIM = {s["name"]: s for s in json.loads((ROOT / "stimuli" / "stimuli.json").read_text())}


def parse(ans, n_notes):
    nums = {int(x) for x in re.findall(r"\d+", ans or "")}
    return sorted(x for x in nums if 1 <= x < n_notes)  # the final note is not a boundary


def score(pred, truth, tol=TOL):
    used, hits = set(), 0
    for p in pred:
        for t in truth:
            if t not in used and abs(p - t) <= tol:
                used.add(t); hits += 1; break
    prec = hits / len(pred) if pred else 0.0
    rec = hits / len(truth) if truth else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def chance_f1(k, truth, n_notes, reps=2000, seed=0):
    rng = random.Random(seed)
    k = min(max(k, 1), n_notes - 1)
    return mean(score(sorted(rng.sample(range(1, n_notes), k)), truth)[2] for _ in range(reps))


def main(args):
    if not args:
        sys.exit(__doc__)
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    rows, marks = [], defaultdict(lambda: defaultdict(int))  # marks[(cond,song)][note] = count
    for arg in args:
        cond, path = arg.split("=", 1)
        with open(path, newline="", encoding="utf-8") as fh:
            for r_i, resp in enumerate(csv.DictReader(fh)):
                for col, ans in resp.items():
                    m = re.match(r"\s*(song\d+)", col or "")
                    if not m or m.group(1) not in STIM:
                        continue
                    s = STIM[m.group(1)]
                    pred = parse(ans, s["n_events"])
                    for p in pred:
                        marks[(cond, s["name"])][p] += 1
                    p_, r_, f_ = score(pred, s["boundaries"])
                    rows.append(dict(condition=cond, participant=f"{cond}-{r_i + 1}", song=s["name"],
                                     n_marked=len(pred), precision=p_, recall=r_, f1=f_,
                                     chance_f1=chance_f1(len(pred), s["boundaries"], s["n_events"])))

    with open(out / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print(f"{'condition':<10}{'song':<9}{'N':>4}{'prec':>7}{'recall':>8}{'F1':>7}{'chance':>8}")
    by = defaultdict(list)
    for r in rows:
        by[(r["condition"], r["song"])].append(r)
    for (c, s), rs in sorted(by.items()):
        print(f"{c:<10}{s:<9}{len(rs):>4}{mean(r['precision'] for r in rs):>7.2f}"
              f"{mean(r['recall'] for r in rs):>8.2f}{mean(r['f1'] for r in rs):>7.2f}"
              f"{mean(r['chance_f1'] for r in rs):>8.2f}")
    print("\nOverall by condition:")
    for c in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == c]
        print(f"  {c:<10} F1 = {mean(r['f1'] for r in rs):.2f}   chance = {mean(r['chance_f1'] for r in rs):.2f}"
              f"   ({len({r['participant'] for r in rs})} participants)")

    with open(out / "agreement.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["condition", "song", "note", "times_marked", "is_true_boundary"])
        for (c, s), counts in sorted(marks.items()):
            for note in range(1, STIM[s]["n_events"]):
                w.writerow([c, s, note, counts.get(note, 0), int(note in STIM[s]["boundaries"])])
    print(f"\nWrote {out / 'scores.csv'} and {out / 'agreement.csv'}")


if __name__ == "__main__":
    main(sys.argv[1:])
