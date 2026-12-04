"""LaTeX tables generated from the stored-result summaries."""

from decimal import Decimal, ROUND_HALF_UP


def fingerprint_tex(influence, accuracy):
    lines = [
        r"\begin{table}[t]\centering\footnotesize",
        r"\caption{Historical TabPFN v2.5 fingerprint comparison, one estimator. Magic influence exponents over $64$--$512$ rows are means (SE) over six seeds; larger $\alpha$ means faster decay. $\Delta$ is the seed-paired fingerprint-off minus shipped conditional contrast: each configuration selects its own correctly classified queries. It is not an effect on common queries. Mean pair influence is the principal descriptive endpoint here; the historical registered primary was a sampled maximum. The all-deletion maximum remains distinct on both scales. Accuracy pools paired changes over fourteen datasets (336 cells, 200 fixed queries per dataset); its SE and $95\%$ $t$ interval use dataset means. No equivalence test was performed; the vendor-default ensemble was not tested fingerprint-off.}",
        r"\label{tab:fingerprint-summary}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llccc}\toprule",
        r"Influence statistic & Scale & Shipped & Fingerprint off & $\Delta$ (SE)\\\midrule",
    ]
    for row in influence:
        stat = r"Mean pair, $k=32$" if row["statistic"].startswith("mean") else r"Maximum pair, $k=n$"
        values = [f"${row[k]:.3f}$ ({row[se]:.3f})" for k, se in [
            ("shipped", "shipped_SE"), ("fingerprint_off", "fingerprint_off_SE")]]
        values.append(f"$+{row['paired_difference']:.3f}$ ({row['paired_SE']:.3f})")
        lines.append(" & ".join([stat, row["scale"], *values]) + r" \\")
    # Round the exact accuracy-count tie consistently with the existing paper.
    mean_pp = Decimal(str(round(100 * accuracy["delta"], 12))).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    se_pp = accuracy["SE"] * 100
    lo, hi = [100 * x for x in accuracy["ci95"]]
    lines += [r"\midrule",
              r"\multicolumn{5}{l}{Paired accuracy change, fourteen datasets: "
              + f"$+{mean_pp:.2f}$ ({se_pp:.2f}) percentage points." + r"}\\",
              r"\multicolumn{5}{l}{Dataset-level $95\%$ interval: "
              + f"$[{lo:+.2f},{hi:+.2f}]$ percentage points." + r"}\\",
              r"\bottomrule\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def sensitivity_tex(arms):
    lines = [
        r"\begin{table}[h]\centering\scriptsize",
        r"\caption{Post-hoc leave-one-context-size-out probability-spread slopes on disjoint higgs supports. Each column names the omitted size; `none' reproduces the published full fit. Windows are $1024$--$16{,}384$, except $\dagger$: Mitra and XGBoost use $1024$--$8192$. Mitra retains its package cap; XGBoost's larger measurements fail the floor rule. V1's extension exceeds its $1024$ cap. Detailed $95\%$ support-only intervals, retained sizes, draw counts, exclusions, and resampling modes are in \texttt{expected\_results/spread\_leave\_one\_out.csv}.}",
        r"\label{tab:spread-loo}", r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrrrr}\toprule",
    ]
    lines += [r"& \multicolumn{6}{c}{Omitted context size}\\",
              r"\cmidrule(lr){2-7}",
              r"Model & none & $1024$ & $2048$ & $4096$ & $8192$ & $16{,}384$\\\midrule"]
    labels = {"logistic regression": "logreg", "logistic regression C=1e6": r"logreg, $C=10^6$", "sqrt(n)-NN": r"$\sqrt n$-NN"}
    for arm in arms:
        label = labels.get(arm["model"], arm["model"])
        if arm["n_max"] == 8192:
            label += r"$^\dagger$"
        by_omit = {f["omitted_n"]: f for f in arm["fits"]}
        vals = [f"${by_omit[n]['point']:.3f}$" if n in by_omit and "point" in by_omit[n] else "---"
                for n in [None, 1024, 2048, 4096, 8192, 16384]]
        lines.append(" & ".join([label, *vals]) + r" \\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"
