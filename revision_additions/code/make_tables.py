"""LaTeX tables for R1, R3 and R4 from the scored JSON files (no hand-typed numbers).
Usage: python make_tables.py <tables_dir> [r1] [r3] [r4]"""
import json, os, sys

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = sys.argv[1]
parts = sys.argv[2:] or ["r1", "r3", "r4"]


def r1():
    S = json.load(open(os.path.join(RES, "r1_scored.json")))
    rows = S["rows"]
    order = sorted(rows, key=lambda d: rows[d]["slope"]["v25"])
    lines = []
    for d in order:
        r = rows[d]; s = r["slope"]; dr = r["drift"]
        def closest(t):
            return abs(s[t] - s["rf"]) < min(abs(s[t] - s["logreg"]), abs(s[t] - s["hgb"]))
        mark = lambda t: ""
        flag = "$^\\ast$" if r["hgb_flagged"] else ""
        lines.append(f"{d.replace('_', ' ')}{flag} & ${s['v25']:+.2f}${mark('v25')} & ${s['tabicl']:+.2f}${mark('tabicl')} & "
                     f"${s['rf']:+.2f}$ & ${s['hgb']:+.2f}$ & ${s['logreg']:+.2f}$ & "
                     f"{dr['v25']:.2f} & {dr['tabicl']:.2f} & {dr['rf']:.2f} & {dr['hgb']:.2f} & {dr['logreg']:.2f} \\\\")
    reg, sens = S["registered"], S["sensitivity"]
    tex = r"""\begin{table}[h]\centering\scriptsize
\caption{R1: spread slopes (probability scale) and drift/spread on the stored
draws of fourteen datasets ($64$--$512$ rows; higgs and magic $64$--$1024$). Checkpoint and
logistic-regression predictions are stored; forest and boosting fits are new, on identical
draws and queries. $^\ast$: some boosting supports used the addendum's
fallback. Drift uses split halves of the overlapping draws.}
\label{tab:r1}
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{l ccccc ccccc}
\toprule
& \multicolumn{5}{c}{spread slope} & \multicolumn{5}{c}{drift/spread}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Dataset & v2.5 & TabICLv2 & forest & boosting & logreg & v2.5 & TabICLv2 & forest & boosting & logreg\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUT, "tab_r1.tex"), "w").write(tex)
    print("R1 registered:", reg, "sensitivity:", sens)


def r3():
    S = json.load(open(os.path.join(RES, "r3_scored.json")))
    lab = {"v25A": "TabPFN v2.5, fp off", "tabicl": "TabICLv2", "v25": "TabPFN v2.5, shipped", "logreg": "logreg"}
    L = []
    for m in ("v25A", "tabicl", "v25", "logreg"):
        cells = []
        for d in ("magic", "pol"):
            v = S["influence"].get(f"{d}_{m}")
            cells.append(f"{v['L']:.2f} & {v['R']:.2f}" if v else "-- & --")
        L.append(f"{lab[m]} & " + " & ".join(cells) + " \\\\")
    sp = S["spread"]; labs = {"v25": "TabPFN v2.5, shipped", "v25A": "TabPFN v2.5, fp off", "tabicl": "TabICLv2", "rf": "random forest", "logreg": "logreg"}
    SP = []
    for m in ("v25", "v25A", "tabicl", "rf", "logreg"):
        cells = []
        for d in ("magic", "pol", "wilt", "higgs"):
            v = sp.get(f"{d}_{m}")
            if v:
                lv = v["level512"]; sl = v["slope"]
                cells.append(f"{float(lv['0.0']):.3f}/{float(lv['0.2']):.3f} & ${float(sl['0.0']):+.2f}$/${float(sl['0.2']):+.2f}$")
            else:
                cells.append("-- & --")
        SP.append(f"{labs[m]} & " + " & ".join(cells) + " \\\\")
    tex = r"""\begin{table}[h]\centering\scriptsize
\caption{R3, label noise. Top: $n=256$, 10\% of support labels flipped, six seeds,
50 queries. $L$: mean log-odds response of flipped rows in the query's nearest 10\% over
flipped rows elsewhere. $R$: flipped over clean deleted rows. Bottom: spread at $n=512$ and
slope over $128$--$1024$ without and with 20\% flipped labels (24 draws, 200 queries).}
\label{tab:r3}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l cc cc}
\toprule
& \multicolumn{2}{c}{magic} & \multicolumn{2}{c}{pol}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Model & $L$ & $R$ & $L$ & $R$\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\setlength{\tabcolsep}{2.2pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{l cc cc cc cc}
\toprule
& \multicolumn{2}{c}{magic} & \multicolumn{2}{c}{pol} & \multicolumn{2}{c}{wilt} & \multicolumn{2}{c}{higgs}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Model & spread$_{512}$ & slope & spread$_{512}$ & slope & spread$_{512}$ & slope & spread$_{512}$ & slope\\
\midrule
""" + "\n".join(SP) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    open(os.path.join(OUT, "tab_r3.tex"), "w").write(tex)
    print("R3:", S["scored"])


def r4():
    S = json.load(open(os.path.join(RES, "r4_scored.json")))
    lab = {"v25": "TabPFN v2.5, shipped", "v25A": "TabPFN v2.5, fingerprint off", "tabicl": "TabICLv2",
           "logreg": "logistic regression"}
    lines = []
    for d in ("higgs", "magic"):
        lines.append(r"\midrule" + "\n" + r"\multicolumn{5}{l}{\emph{" + d + r"}}\\")
        for m in ("v25", "v25A", "tabicl", "logreg"):
            for mm in (5, 26):
                v = S.get(f"{d}_{m}_m{mm}")
                if v:
                    cells = (f"${100*v['mean'][0]:+.2f}$ $[{100*v['lo'][0]:+.2f}, {100*v['hi'][0]:+.2f}]$ & "
                             f"${v['mean'][1]:+.4f}$ $[{v['lo'][1]:+.4f}, {v['hi'][1]:+.4f}]$ & "
                             f"${v['mean'][2]:+.4f}$ $[{v['lo'][2]:+.4f}, {v['hi'][2]:+.4f}]$")
                else:
                    cells = "-- & -- & --"
                lines.append(f"{lab[m]} & {mm} & {cells} \\\\")
    tex = r"""\begin{table}[h]\centering\scriptsize
\caption{R4, removing the most influential rows. $n=512$, six seeds: rows ranked
by mean influence over 50 ranking queries; the top $m$ removed, against $m$ random rows (mean
of five sets); refit and evaluated on 2000 other test rows. Entries: top minus random, with
$t_5$ 95\% intervals; accuracy in percentage points, log-loss in nats, Brier score in squared probability units. Negative log-loss means
removing influential rows helps.}
\label{tab:r4}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l c ccc}
\toprule
Model & $m$ & $\Delta$ accuracy & $\Delta$ log-loss & $\Delta$ Brier\\
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUT, "tab_r4.tex"), "w").write(tex)


for p in parts:
    {"r1": r1, "r3": r3, "r4": r4}[p]()
