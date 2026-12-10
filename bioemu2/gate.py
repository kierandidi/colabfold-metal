"""The native Metal BioEmu2's regression gate - colabfold-cuda's bioemu2/gate.py without its oracle arm (that arm reads
dumps made by hand from af3-any-model's port, which no Mac keeps):

  folds    - real targets through ./cf-bioemu2 (--fast, 200 steps, 5 samples, seed 0), held to this chip's baseline:
             6MRR's CA RMSD to its crystal (the first sample's, the mean and the best) in structure and equilibrium
             mode, the bond geometry of a ligand, an atomised phosphoserine and two nucleic chains (af3/bonds.py), and
             a propagation chain from the 6MRR fold's first sample.
  served   - the fold cases again on one resident server, as the worker runs it (served.py), each held to its own
             cold fold: what a fresh process cannot see (state one job leaves the next).

    python3 bioemu2/gate.py                 # both arms against this chip's baseline
    python3 bioemu2/gate.py --write         # re-record it
    python3 bioemu2/gate.py --only=folds    # one arm (or a case name: 6mrr, 6mrr-equilibrium, 6mrr-gol-sep, rna-dna,
                                            # propagation)
    python3 bioemu2/gate.py --tmp=<dir>     # its folds' files there (default: metal-bioemu2-gate in the temp dir)

A baseline is this chip's (gate_baseline.py): a fold does not reproduce to the digit on another GPU. The tolerances
are CUDA's: a BioEmu2 sample is a sample (five at one seed span ~0.5 A).
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIX = os.path.join(REPO, "fixtures")
JOBS = os.path.join(FIX, "bioemu2")
sys.path.insert(0, REPO)
import gate_baseline  # noqa: E402

if "-h" in sys.argv or "--help" in sys.argv:
    print(__doc__)
    sys.exit(0)


def option(name, fallback):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), fallback)


BASELINE = gate_baseline.baseline(HERE, write="--write" in sys.argv)
TMP = option("tmp", os.path.join(tempfile.gettempdir(), "metal-bioemu2-gate"))
TOL_RMSD, TOL_MEAN, TOL_BOND = 0.15, 0.10, 0.01


def score(pdb, ref):
    """af3/score.py (the AF3 gate's scorer: CA pairing by sequence, Kabsch without numpy): (CA RMSD to ref, the
    prediction's median consecutive CA-CA)."""
    out = subprocess.run([sys.executable, os.path.join(REPO, "af3", "score.py"), pdb, ref], capture_output=True, text=True).stdout
    m = re.search(r"CA RMSD ([\d.]+) A .*CA-CA median ([\d.]+)", out)
    if not m:
        raise RuntimeError(f"af3/score.py {pdb}: {out.strip()[-200:]}")
    return float(m.group(1)), float(m.group(2))


def rmsd_to(pdb, ref):
    return score(pdb, ref)[0]


def caca(pdb):
    """The median consecutive CA-CA distance (a chain is 3.6-4.0 A)."""
    return score(pdb, pdb)[1]


def fold(name, inputs):
    os.makedirs(TMP, exist_ok=True)
    pdb = os.path.join(TMP, name + ".pdb")
    for f in glob.glob(os.path.join(TMP, name + "*.pdb")):
        os.remove(f)
    p = subprocess.run([os.path.join(REPO, "cf-bioemu2"), f"--out={pdb}", *inputs, "--samples=5", "--steps=200", "--seed=0",
                        "--fast"], capture_output=True, text=True)
    text = p.stdout + p.stderr
    if p.returncode or not os.path.exists(pdb):
        return None, text, None
    samples = [pdb] + [os.path.join(TMP, f"{name}_sample-{k}.pdb") for k in range(1, 100)
                       if os.path.exists(os.path.join(TMP, f"{name}_sample-{k}.pdb"))]
    return samples, text, re.search(r"sampler ([\d.]+) ms", text)


def bonds(pdb, codes):
    b = subprocess.run([sys.executable, os.path.join(REPO, "af3", "bonds.py"), pdb, codes], capture_output=True, text=True).stdout
    return {cls: float(m.group(1)) for cls in ("ligand", "nucleic") for m in [re.search(cls + r" ([\d.]+)", b)] if m}


def fold_cases():
    crystal = os.path.join(FIX, "6mrr-crystal.pdb")

    def score6mrr(samples):
        r = [rmsd_to(s, crystal) for s in samples]
        return {"rmsd": round(r[0], 3), "mean": round(sum(r) / len(r), 3), "best": round(min(r), 3),
                "caca": round(caca(samples[0]), 3)}
    job = lambda name: "--job=" + os.path.join(JOBS, name + ".json")
    return {
        "6mrr": ([job("6mrr")], score6mrr),
        "6mrr-equilibrium": ([job("6mrr"), "--mode=equilibrium"], score6mrr),
        "6mrr-gol-sep": ([job("6mrr-gol-sep")], lambda s: {**score6mrr(s), **bonds(s[0], "GOL,SEP")}),
        "rna-dna": ([job("rna-dna")], lambda s: bonds(s[0], "A,C,G,U,DA,DC,DG,DT")),
    }


def propagation():
    """Two 1 ns steps from the 6MRR fold's first sample: each frame stays a chain and near where it started."""
    start = os.path.join(TMP, "6mrr.pdb")
    if not os.path.exists(start):
        return {"error": "no 6mrr fold to propagate from (run the folds arm)"}
    samples, text, timing = fold("6mrr-propagate", ["--job=" + os.path.join(JOBS, "6mrr.json"), "--propagate-from=" + start,
                                                    "--lag-ns=1", "--propagation-steps=2"])
    if not samples:
        return {"error": text.strip().splitlines()[-1] if text.strip() else "failed"}
    # sample i * 2 + k is trajectory i, step k + 1
    first = [rmsd_to(samples[i * 2], start) for i in range(len(samples) // 2)]
    return {"frames": len(samples), "step1": round(sum(first) / len(first), 3), "caca": round(caca(samples[-1]), 3),
            "ms": float(timing.group(1)) if timing else None}


def report(name, got, base, write):
    if "error" in got:
        print(f"{name:24s} FAILED: {got['error']}", flush=True)
        return 1
    want = base.get(name)
    verdict, bad = ("recorded", 0) if write else ("NEW (no baseline)", 0)
    if want and not write:
        ok = True
        for k, v in want.items():
            if k in ("ms", "frames") or k not in got or got[k] is None:
                continue
            tol = TOL_MEAN if k == "mean" else TOL_RMSD if k in ("rmsd", "best", "step1") else TOL_BOND if k in ("ligand", "nucleic") \
                else 0.05 if k == "caca" else 0
            ok = ok and abs(got[k] - v) <= tol
        if "frames" in want and got.get("frames") != want["frames"]:
            ok = False
        verdict, bad = ("ok" if ok else "MOVED") + f" (baseline {json.dumps({k: v for k, v in want.items() if k != 'ms'})})", int(not ok)
    if write:
        base[name] = got
    print(f"{name:24s} " + "  ".join(f"{k} {v}" for k, v in got.items()) + f"  {verdict}", flush=True)
    return bad


def served_arm():
    """The fold cases again on one resident server, as python/localfold/worker.py runs it (--fast), each held to its own
    cold fold above - its first sample (served.py; colabfold-cuda bed641ad, the step conditioning recognised by its
    buffer's address, was this class)."""
    from served import served, split, weights
    server = [os.path.join(REPO, "cf-bioemu2"), "-", f"--weights={weights('bioemu2')[0]}", "--fast"]
    jobs = []
    for name, (inputs, _) in fold_cases().items():
        featurise, fold_flags = split(inputs)
        jobs.append((name, [os.path.join(REPO, "cpp", "featurise", "bioemu2-featurise"), "{dir}", *featurise],
                     fold_flags + ["--samples=5", "--steps=200", "--seed=0"], os.path.join(TMP, name + ".pdb")))
    print("served on one bioemu2 server:", flush=True)
    problems = served("bioemu2", server, jobs, TMP)
    for p in problems:
        print(f"{'served':24s} FAILED: {p}", flush=True)
    print(f"{'served':24s} " + ("ok" if not problems else f"{len(problems)} problem(s)"), flush=True)
    return len(problems)


def main():
    write = "--write" in sys.argv
    only = option("only", None)
    only = only.split(",") if only else None
    base = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    failed = 0
    cases = fold_cases()
    if not only or "folds" in only or any(c in only for c in (*cases, "propagation")):
        for name, (inputs, scorer) in cases.items():
            if only and "folds" not in only and name not in only:
                continue
            samples, text, timing = fold(name, inputs)
            got = {"error": text.strip().splitlines()[-1] if text.strip() else "failed"} if not samples else scorer(samples)
            if samples and timing:
                got["ms"] = float(timing.group(1))
            failed += report(name, got, base, write)
        if not only or "folds" in only or "propagation" in only:
            failed += report("6mrr-propagation", propagation(), base, write)
    if not only or "served" in only:
        failed += served_arm()
    if write:
        json.dump(base, open(BASELINE, "w"), indent=1, sort_keys=True)
        print(f"wrote {BASELINE}")
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)
    print("bioemu2 gate: ok")


if __name__ == "__main__":
    main()
