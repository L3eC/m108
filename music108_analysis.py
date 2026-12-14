"""Does equalizing the rhythm change how much listeners agree on phrase endings?

Agreement statistic: Fleiss' kappa, computed separately for each group on each song.
  - subjects   = the notes of the song (1 .. n_events)
  - raters     = the people in the group who answered that song
  - categories = "phrase ending" / "not a phrase ending"
Test: permutation test on the Yes/No labels, statistic = kappa(Yes) - kappa(No),
with Holm correction across the four songs.
"""
import numpy as np

from music108 import main_list

N_PERMS = 20_000
TOL = 1          # +/- tolerance in notes (see dilate())
rng = np.random.default_rng(108)

# Number of notes in each survey song (= last counter number), from
# ~/claudesafe/m108/stimuli/stimuli.json: song01, song02, song11, song12.
N_EVENTS = [29, 43, 38, 44]
N_SONGS = len(N_EVENTS)

labels = np.array([p[0] for p in main_list])   # True = Yes (original rhythm)


# ---------- data as 0/1 matrices ----------
def rating_matrix(k):
    """People x notes matrix for song k: 1 if the person marked that note as an ending.
    Also returns which people answered the song at all (blank answers are left out,
    because Fleiss' kappa needs every rater to rate every subject)."""
    X = np.zeros((len(main_list), N_EVENTS[k]), dtype=int)
    for i, p in enumerate(main_list):
        for note in p[k + 1]:
            if 1 <= note <= N_EVENTS[k]:
                X[i, note - 1] = 1
    answered = X.any(axis=1)
    return X, answered


def dilate(X, tol=TOL):
    """+/- tol tolerance: a mark on note i also counts as a mark on notes i-tol .. i+tol.
    Two people who marked neighbouring notes then agree on both of them."""
    D = X.copy()
    for s in range(1, tol + 1):
        D[:, s:] |= X[:, :-s]
        D[:, :-s] |= X[:, s:]
    return D


# ---------- Fleiss' kappa ----------
def fleiss_kappa(X):
    """Fleiss' kappa for a raters x subjects 0/1 matrix (two categories).

    For each subject (note) i with n raters, y_i of whom said "ending":
        P_i   = [y_i(y_i - 1) + (n - y_i)(n - y_i - 1)] / [n(n - 1)]
              = share of rater pairs that agree on note i
        P_bar = mean of P_i over notes           (observed agreement)
        p     = overall share of "ending" ratings
        P_e   = p^2 + (1 - p)^2                   (agreement expected by chance)
        kappa = (P_bar - P_e) / (1 - P_e)
    """
    n = X.shape[0]
    y = X.sum(axis=0)
    P_i = (y * (y - 1) + (n - y) * (n - y - 1)) / (n * (n - 1))
    P_bar = P_i.mean()
    p = y.sum() / (n * X.shape[1])
    P_e = p ** 2 + (1 - p) ** 2
    return (P_bar - P_e) / (1 - P_e)


# ---------- prepare one analysis variant ----------
def prepare(tol=TOL, drop_final=False):
    """Per song: (ratings of the people who answered, their labels-index)."""
    songs = []
    for k in range(N_SONGS):
        X, answered = rating_matrix(k)
        if tol:
            X = dilate(X, tol)
        if drop_final:
            # remove the last note, and the notes within tol of it, as subjects
            X = X[:, : N_EVENTS[k] - 1 - tol]
        songs.append((X, answered))
    return songs


def statistic(songs, lab):
    """Per song kappa(Yes) - kappa(No), plus the mean across songs."""
    diffs = np.array([fleiss_kappa(X[lab & ans]) - fleiss_kappa(X[~lab & ans])
                      for X, ans in songs])
    return diffs.mean(), diffs


def permutation_test(songs):
    obs_mean, obs_songs = statistic(songs, labels)
    null_mean = np.empty(N_PERMS)
    null_songs = np.empty((N_PERMS, N_SONGS))
    for t in range(N_PERMS):
        shuffled = rng.permutation(labels)   # same group sizes, random membership
        null_mean[t], null_songs[t] = statistic(songs, shuffled)
    # two-sided p-values, with the +1 correction so p is never exactly 0
    p_mean = (np.sum(np.abs(null_mean) >= abs(obs_mean)) + 1) / (N_PERMS + 1)
    p_songs = (np.sum(np.abs(null_songs) >= np.abs(obs_songs), axis=0) + 1) / (N_PERMS + 1)
    return obs_mean, obs_songs, p_mean, p_songs


def holm(pvals):
    """Holm-Bonferroni adjustment: multiply the smallest p by m, the next by m-1, ...
    and keep the adjusted values non-decreasing."""
    pvals = np.asarray(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(np.argsort(pvals)):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj


def report(name, songs):
    obs_mean, obs_songs, p_mean, p_songs = permutation_test(songs)
    p_holm = holm(p_songs)
    print(f"\n=== {name} ===")
    print(f"{'song':>5} {'n Yes':>6} {'n No':>5} {'k Yes':>7} {'k No':>7} {'diff':>7} "
          f"{'p':>8} {'p(Holm)':>8}")
    for k, (X, ans) in enumerate(songs):
        ky, kn = fleiss_kappa(X[labels & ans]), fleiss_kappa(X[~labels & ans])
        sig = "*" if p_holm[k] < 0.05 else ""
        print(f"{k + 1:>5} {(labels & ans).sum():>6} {(~labels & ans).sum():>5} "
              f"{ky:7.3f} {kn:7.3f} {obs_songs[k]:+7.3f} {p_songs[k]:8.4f} {p_holm[k]:8.4f} {sig}")
    print(f"{'all':>5} {'':>6} {'':>5} {'':>7} {'':>7} {obs_mean:+7.3f} {p_mean:8.4f}"
          f"   <- main test")


if __name__ == "__main__":
    print(f"Yes (original rhythm): n={labels.sum()}   No (equalized): n={(~labels).sum()}")
    print("Statistic: Fleiss' kappa per group per song;  p shown as 0.0000 means p < 0.0001")
    report(f"A. Main test: +/-{TOL} note tolerance", prepare())
    report(f"B. +/-{TOL} tolerance, final note removed", prepare(drop_final=True))
    report("C. Exact notes, no tolerance (standard Fleiss' kappa)", prepare(tol=0))
