"""Recent-steps test. python3 revision/g2_history.py  (CPU only, existing traces)

New E = model E(m, t) x recent (measured / predicted), using only steps <= i - delay of the same run.
PASS MARK (written before the first run of this version was seen):
  main    - step-time MAPE below the no-experts model on every held-out load at every delay (1, 2, 4).
  strict  - also below the no-experts model given the same ratio correction from recent step times.
The averaging decay is chosen on training loads only."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze
import models

DECAYS, DELAYS = (0.0, 0.5, 0.8, 0.9, 0.95), (1, 2, 4)


def mape(p, y):
    return 100 * np.mean(np.abs(p - y) / y)


def recent_ratio(ratio, decay, delay):
    """Exponential average of ratio[0 .. i-delay] for each step i; 1 when there is no history."""
    out, s, w = np.ones(len(ratio)), 0.0, 0.0
    for i in range(delay, len(ratio)):
        s, w = decay * s + ratio[i - delay], decay * w + 1
        out[i] = s / w
    return out


def no_expert_features(c):
    m, h = c["m"], (c["m"] > 32) * 1.0
    return [m, np.log(m), np.log(c["t"]), h, h * np.log(m)]


def expert_features(c, e):
    h = (c["m"] > 32) * 1.0
    return [c["m"], e, h, h * e]


def fit_time(train, feats):
    f = models.fit_linear([np.concatenate(v) for v in zip(*[feats(c) for c in train])],
                          np.concatenate([c["ms"] for c in train]))
    return lambda c: f(feats(c))


def correct(train, pred, key, delay, cap=None):
    """pred x recent (measured / predicted), decay picked on the training cells."""
    def apply(c, decay):
        p = pred(c)
        q = p * recent_ratio(c[key] / p, decay, delay)
        return q if cap is None else np.minimum(q, cap)
    best = min(DECAYS, key=lambda d: np.mean([mape(apply(c, d), c[key]) for c in train]))
    return (lambda c: apply(c, best)), best


def main():
    r = np.random.default_rng(0).uniform(.8, 1.2, 60)
    changed = r.copy()
    changed[30:] = 9
    for d in DELAYS:  # step i must not depend on anything later than i - delay
        assert np.allclose(recent_ratio(r, .8, d)[:30 + d], recent_ratio(changed, .8, d)[:30 + d])

    cells = list(analyze.load_verify("results_revision/trace").values())
    loads = sorted({c["load"][1] for c in cells}, key=float)
    wins = {"main": 0, "strict": 0}
    for delay in DELAYS:
        rows, cell_wins, decays = {}, 0, []
        for held in loads:
            train = [c for c in cells if c["load"][1] != held]
            test = [c for c in cells if c["load"][1] == held]
            cat = lambda k: np.concatenate([c[k] for c in train])
            g = models.fit_footprint(cat("m"), cat("t"), cat("e"), True)
            e_model = lambda c: g(c["m"], c["t"])
            e_new, d_e = correct(train, e_model, "e", delay, models.N_EXPERTS)
            plain = fit_time(train, no_expert_features)
            plain_new, d_t = correct(train, plain, "ms", delay)
            decays.append((d_e, d_t))
            preds = {"E  model": (e_model, "e"), "E  model x recent ratio": (e_new, "e"),
                     "T  no experts": (plain, "ms"),
                     "T  no experts x recent time ratio": (plain_new, "ms"),
                     "T  model E": (fit_time(train, lambda c: expert_features(c, e_model(c))), "ms"),
                     "T  corrected E": (fit_time(train, lambda c: expert_features(c, e_new(c))), "ms"),
                     "T  measured E (ceiling)": (fit_time(train, lambda c: expert_features(c, c["e"])), "ms")}
            for name, (f, key) in preds.items():
                rows.setdefault(name, []).append(
                    mape(np.concatenate([f(c) for c in test]), np.concatenate([c[key] for c in test])))
            new = preds["T  corrected E"][0]
            cell_wins += sum(mape(new(c), c["ms"]) < mape(plain(c), c["ms"]) for c in test)
            wins["main"] += rows["T  corrected E"][-1] < rows["T  no experts"][-1]
            wins["strict"] += rows["T  corrected E"][-1] < rows["T  no experts x recent time ratio"][-1]
        print(f"\ndelay {delay}   held-out rate: " + "  ".join(f"{x:>5s}" for x in loads) + f"   mean    decays (E, T) {decays}")
        for name, v in rows.items():
            print(f"  {name:34s}" + "  ".join(f"{x:5.2f}" for x in v) + f"  {np.mean(v):5.2f}")
        print(f"  corrected E beats no-experts in {cell_wins}/{len(cells)} cells")
    n = len(DELAYS) * len(loads)
    for k, v in wins.items():
        print(f"{k.upper():7s} {v}/{n}  {'PASS' if v == n else 'FAIL'}")


if __name__ == "__main__":
    main()
