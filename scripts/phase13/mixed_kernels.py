"""Phase 13 -- mixed kernels (docs/logs/PHASE13_LOG.md, "2026-12-16 (mixed kernels)"), an extra study outside Phase 11: 3x3 and
2x2 in one net. Does the order of the alternation matter (2-3-2-3-2 vs Phase 11's 3-2-3-2-3), and where does a stage with one 3x3
and one 2x2 conv sit between the two pure bodies? The new nets are phase_13_mixed_kernels{,_seed43,_seed44}; their partners are
read from Phase 11 and phase_13_hybrids. Phase 11's figures and tables never read these runs.

    cells.csv      per net: test top-1 FP32 / INT8, mean over its seeds, n, FP32 min / max, MACs
    contrasts.csv  per matched pair: B - A of the seed means, the band of that difference and the log's verdict

    python -m scripts.phase13.mixed_kernels
"""
import numpy as np
import pandas as pd

from scripts.phase11.analyze_geometry import ROOT, RUNS, load

TABLES = ROOT / "results/phase_13_mixed_kernels"
BAND = 0.8  # pp: a single-run difference's band (PHASE11_LOG); between n-seed means BAND / sqrt(n): 0.46 at 3 seeds
BODIES = {"AlexNet GAP": "alexnet_{}_stride2_2pool2x2_map8_gap_bn", "AlexNet FC": "alexnet_{}_stride2_2pool2x2_map8_fcdrop_bn",
          "AlexNet 2 por estágio": "alexnet_{}stacked_stride1_2pool2x2_map16_gap_bn",
          "VGG16 GAP": "vgg16_{}_stride1_5pool2x2_map2_gap_bn"}
KERNELS = ("k3x3", "k2x2", "kalt3-2", "kalt2-3")
PAIRS = [("kalt3-2", "kalt2-3"), ("k3x3", "kalt3-2"), ("k2x2", "kalt3-2"), ("k3x3", "kalt2-3"), ("k2x2", "kalt2-3")]  # (A, B)


def cells(df):
    keys = {b.format(k): (body, k) for body, b in BODIES.items() for k in KERNELS}
    df = df[df.key.isin(keys) & df.fp32.notna()]
    twice = df[df.duplicated(["key", "seed"], keep=False)]
    assert twice.empty, f"a cell's seed ran in two experiments: {twice[['exp', 'key', 'seed']].values.tolist()}"
    c = df.groupby("key").agg(n=("seed", "count"), fp32=("fp32", "mean"), fp32_min=("fp32", "min"), fp32_max=("fp32", "max"),
                              int8=("int8", "mean"), macs=("macs_eff_m", "mean")).reset_index()
    c.insert(0, "body", c.key.map(lambda k: keys[k][0]))
    c.insert(1, "kernels", c.key.map(lambda k: keys[k][1]))
    return c.sort_values(["body", "macs"], ignore_index=True)


def contrasts(c):
    v, rows = c.set_index(["body", "kernels"]), []
    for body in BODIES:
        for a, b in PAIRS:
            if (body, a) not in v.index or (body, b) not in v.index:
                continue
            A, B = v.loc[(body, a)], v.loc[(body, b)]
            r = dict(body=body, A=a, B=b, n_A=A.n, n_B=B.n, macs_change_pct=100 * (B.macs / A.macs - 1),
                     band=BAND * np.sqrt((1 / A.n + 1 / B.n) / 2))
            for p in ("fp32", "int8"):
                r[f"d_{p}"] = B[p] - A[p]
                # the rule is read at 3 seeds
                r[f"verdict_{p}"] = ("menos de 3 seeds" if min(A.n, B.n) < 3 else "empate" if abs(r[f"d_{p}"]) <= r["band"]
                                     else "B acima" if r[f"d_{p}"] > 0 else "B abaixo")
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    df = pd.concat([load(*RUNS), load(*RUNS, prefix="phase_13_")], ignore_index=True)
    if df.empty or not df.exp.str.startswith("mixed_kernels").any():  # load() strips the phase_13_ prefix
        print("no phase_13_mixed_kernels run yet")
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    c = cells(df)
    d = contrasts(c)
    c.to_csv(TABLES / "cells.csv", index=False, float_format="%.4f")
    d.to_csv(TABLES / "contrasts.csv", index=False, float_format="%.4f")
    print(c.drop(columns="key").round(2).to_string(index=False))
    print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
