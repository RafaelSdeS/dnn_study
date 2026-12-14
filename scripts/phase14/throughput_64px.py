"""Simulated 64 px (and 224 px) throughput of the 16 nets on the Winograd-FPGA accelerator (PHASE14_LOG 2026-12-02).

Reads `results/phase_14_winograd_numerics/gate64/`: a copy (md5-checked, 2026-12-03) of the sibling's unversioned
`scripts/avaliacao_redes/results_gate64/` -- the 48 bit-exact records of its `run_gate64.sh` (2026-12-01 17:00 -> 12-02 04:36;
`<netlist>/<net>.json`, xsim, `--pad-wpr`) and their GOPS at the verified Fmax from its
`gops_por_rede.py --build --out results_gate64/gops_por_rede_64.csv` (Fmax rule and guards are the sibling's; f43v3 170.94 MHz).
The run's logs stay in the sibling (`logs_gate64/`).
`gate224/`: the same for 224 px (2026-12-13, md5-checked): the 48 bit-exact records of the sibling's `results_gate224/`
(xsim, 2026-10-28, no `--pad-wpr`: no map is under a tile there) and `gops_por_rede_224.csv` from its `gops_por_rede.py --build`
(same netlists and verified Fmax as at 64 px). Writes `throughput_224px.csv` beside the 64 px one, same columns.
Writes `results/phase_14_winograd_numerics/throughput_64px.csv`: one row per net x line, over the layers the line
covers, and again over the layers all three lines cover (F(6,3) drops the layers whose output is under its tile).
Strict ops = 2 * 9 * out^2 * c_out * n_ic per layer, which adds up to the record's `gop_strict`.

    python -m scripts.phase14.throughput_64px
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

NETLIST = {"f23": "f23", "f43": "f43v3", "f63": "f63c"}   # line -> calibrated netlist the gate ran
W = Path("results/phase_14_winograd_numerics")


def gop(layers) -> float:
    return sum(2 * 9 * x["out"] ** 2 * x["c_out"] * x["n_ic"] for x in layers) / 1e9


def rows(root: Path, res: int = 64) -> list[dict]:
    gops = {(r["rede"], r["linha"]): r for r in csv.DictReader(open(root / f"gops_por_rede_{res}.csv"))}
    nets = sorted({n for n, _ in gops})
    out = []
    for net in nets:
        rec = {l: json.loads((root / nl / f"{net}.json").read_text()) for l, nl in NETLIST.items()}
        common = set.intersection(*({x["camada"] for x in r["layers"]} for r in rec.values()))
        for line, r in rec.items():
            g = gops[(net, line)]
            assert r["bit_exact"] and r.get("variacao") == ({"pad_wpr": True} if res == 64 else None) and r["resolution"] == res, (net, line)
            fmax = float(g["fmax_verificado_mhz"])
            lc = [x for x in r["layers"] if x["camada"] in common]
            cyc_c = sum(x["ciclos"] for x in lc)
            out.append(dict(
                net=net, line=line, netlist=NETLIST[line], layers=r["layers_total"], layers_common=len(lc),
                macs_fraction=g["frac"], cycles=r["cycles_total"], gop_strict=round(r["gop_strict"], 4),
                fmax_mhz=fmax, gops_strict=round(float(g["gops_estrito"]), 1), eff_pct=round(float(g["eff_pct"]), 1),
                us_per_image=round(r["cycles_total"] / fmax, 1),
                cycles_common=cyc_c, gop_common=round(gop(lc), 4),
                gops_common=round(gop(lc) * fmax * 1e6 / cyc_c, 1) if cyc_c else None,
                us_common=round(cyc_c / fmax, 1), synth=g["synth_label"], adapter_sha256=r["adapter_sha256"]))
    return out


def main() -> None:
    for res in (64, 224):
        rs, out = rows(W / f"gate{res}", res), W / f"throughput_{res}px.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        print(f"{len(rs)} rows -> {out}")


if __name__ == "__main__":
    main()
