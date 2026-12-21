#!/usr/bin/env python3
"""Fit the pair-HMM parameters used by the aligner from development data only.

Usage: fit_hmm_params.py <dev_dir> <out_header> [family ...]

<dev_dir> holds <family>/in.fasta and <family>/ref.fasta (BAliBASE-style,
UPPERCASE = core).  Only families named on the command line are used (all
families when none are given), which allows leave-one-family-out fits.

Fitted quantities (all by simple counting / EM on the supplied references):
  * background residue frequencies (from the unaligned in.fasta residues),
  * the symmetric joint match-emission distribution p(a,b) from pairs of
    residues that share a core (uppercase) reference column, smoothed with a
    pseudocount mass distributed as q(a)q(b),
  * gap-run statistics of pairwise projections: opening rate after a match,
    a two-component geometric mixture for run lengths (short / long insert
    states) and the distribution of the first state.
The script writes a C++ header with plain numeric constants.  It is not
needed at build or run time; it documents how the shipped header was made.
"""
import math
import os
import sys

AA = "ARNDCQEGHILKMFPSTWYV"
IDX = {c: i for i, c in enumerate(AA)}
GAPS = set("-~.+#")


def read_fasta(path):
    out = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            out.append([line[1:].split()[0], []])
        else:
            out[-1][1].append(line)
    return [(n, "".join(p)) for n, p in out]


def fit_mixture(runs, iters=500):
    """EM for P(k) = w g(k; e1) + (1-w) g(k; e2), g geometric on k >= 1."""
    total = sum(runs.values())
    mean = sum(k * c for k, c in runs.items()) / total
    w, e1, e2 = 0.7, 0.3, max(0.5, 1.0 - 1.0 / (2 * mean))
    for _ in range(iters):
        a1 = b1 = a2 = b2 = s1 = 0.0
        for k, c in runs.items():
            f1 = w * (1 - e1) * e1 ** (k - 1)
            f2 = (1 - w) * (1 - e2) * e2 ** (k - 1)
            r = f1 / (f1 + f2) if f1 + f2 > 0 else 0.5
            s1 += c * r
            a1 += c * r * (k - 1)
            b1 += c * r * k
            a2 += c * (1 - r) * (k - 1)
            b2 += c * (1 - r) * k
        w = s1 / total
        e1 = a1 / b1
        e2 = a2 / b2
    if e1 > e2:
        w, e1, e2 = 1 - w, e2, e1
    return w, e1, e2


def resp_short(k, w, e1, e2):
    f1 = w * (1 - e1) * e1 ** (k - 1)
    f2 = (1 - w) * (1 - e2) * e2 ** (k - 1)
    return f1 / (f1 + f2)


def main():
    dev = sys.argv[1]
    out = sys.argv[2]
    fams = sys.argv[3:] or sorted(
        d for d in os.listdir(dev) if os.path.isdir(os.path.join(dev, d)))
    pair = [[0.0] * 20 for _ in range(20)]
    bg = [0.0] * 20
    runs = {}
    n_m_out = 0       # transitions leaving a match state
    n_m_to_gap = 0    # of which open a gap run
    first = {"M": 0.0, "G": []}
    for fam in fams:
        for _, s in read_fasta(os.path.join(dev, fam, "in.fasta")):
            for c in s.upper():
                if c in IDX:
                    bg[IDX[c]] += 1
        rows = [r for _, r in read_fasta(os.path.join(dev, fam, "ref.fasta"))]
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                states = []
                for x, y in zip(rows[a], rows[b]):
                    gx, gy = x in GAPS, y in GAPS
                    if gx and gy:
                        continue
                    if not gx and not gy:
                        states.append("M")
                        core = x.isupper() and y.isupper()
                        if os.environ.get("FIT_ALLPAIRS") == "1":
                            core = True
                        x, y = x.upper(), y.upper()
                        if core and x in IDX and y in IDX:
                            i, j = IDX[x], IDX[y]
                            pair[i][j] += 0.5
                            pair[j][i] += 0.5
                    else:
                        states.append("X" if gy else "Y")
                if not states:
                    continue
                # run-length encode
                k = 0
                prev = None
                while k < len(states):
                    s = states[k]
                    e = k
                    while e < len(states) and states[e] == s:
                        e += 1
                    ln = e - k
                    if s == "M":
                        n_m_out += ln  # every match emits one transition
                        if e == len(states):
                            n_m_out -= 1  # last state has no successor
                    else:
                        runs[ln] = runs.get(ln, 0) + 1
                        if prev == "M":
                            n_m_to_gap += 1
                    if k == 0:
                        if s == "M":
                            first["M"] += 1
                        else:
                            first["G"].append(ln)
                    prev = s
                    k = e
    w, e1, e2 = fit_mixture(runs)
    open_rate = n_m_to_gap / n_m_out
    d1 = open_rate * w / 2.0
    d2 = open_rate * (1 - w) / 2.0
    nfirst = first["M"] + len(first["G"])
    pshort = sum(resp_short(k, w, e1, e2) for k in first["G"])
    plong = len(first["G"]) - pshort
    init = [first["M"] / nfirst, pshort / nfirst / 2, pshort / nfirst / 2,
            plong / nfirst / 2, plong / nfirst / 2]
    # smoothing of the emission matrix
    tb = sum(bg)
    q = [x / tb for x in bg]
    tot = sum(map(sum, pair))
    pseudo = float(os.environ.get("FIT_PSEUDO", "1000"))
    joint = [[pair[i][j] + pseudo * q[i] * q[j] for j in range(20)]
             for i in range(20)]
    z = sum(map(sum, joint))
    joint = [[v / z for v in r] for r in joint]
    marg = [sum(r) for r in joint]
    if out.endswith(".txt"):
        with open(out, "w") as f:
            vals = init + [d1, d2, e1, e2] + marg + [v for r in joint for v in r]
            f.write(" ".join("%.8g" % v for v in vals) + "\n")
        return
    with open(out, "w") as f:
        f.write("// Generated by tools/fit_hmm_params.py from the supplied development\n")
        f.write("// reference alignments (%s).\n" % " ".join(fams))
        f.write("// %d core residue pairs, %d gap runs.\n" % (tot, sum(runs.values())))
        f.write("#pragma once\n")
        f.write("static const char HMM_ALPHABET[] = \"%s\";\n" % AA)
        f.write("static const double HMM_INIT[5] = {%s};\n" % ", ".join("%.6g" % v for v in init))
        f.write("static const double HMM_GAP_OPEN[2] = {%.6g, %.6g};\n" % (d1, d2))
        f.write("static const double HMM_GAP_EXTEND[2] = {%.6g, %.6g};\n" % (e1, e2))
        f.write("static const double HMM_BACKGROUND[20] = {%s};\n" % ", ".join("%.6g" % v for v in marg))
        f.write("static const double HMM_JOINT[20][20] = {\n")
        for i in range(20):
            f.write("  {%s},\n" % ", ".join("%.6g" % joint[i][j] for j in range(20)))
        f.write("};\n")
    sys.stderr.write("open_rate=%.4f w_short=%.3f e1=%.3f e2=%.3f init=%s\n" % (
        open_rate, w, e1, e2, ["%.3f" % v for v in init]))


if __name__ == "__main__":
    main()
