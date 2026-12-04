#!/usr/bin/env python3
"""Reproduce the principal results from stored measurements, without model calls."""

from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "scripts/exp"


def module(name):
    spec = importlib.util.spec_from_file_location(name, EXP / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_csv(path, rows):
    if not rows:
        raise ValueError("No output rows")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Bundle:
    def __init__(self, path):
        self.path = Path(path).resolve()
        if not (self.path / "INDEX.json").is_file():
            raise ValueError(f"Not an extracted run-reference bundle: {path}")
        self.index = json.loads((self.path / "INDEX.json").read_text())
        # Preserve the historical index byte-for-byte; merge dated additions.
        for addition in sorted(self.path.glob("INDEX_ADDITIONS*.json")):
            extra = json.loads(addition.read_text())
            if set(extra["all_dirs"]) & set(self.index["all_dirs"]):
                raise ValueError("Duplicate historical run in index additions")
            self.index["all_dirs"] += extra["all_dirs"]
            for tag, dirs in extra["tag_to_dirs"].items():
                if tag in self.index["tag_to_dirs"]:
                    raise ValueError("Duplicate historical tag in index additions")
                self.index["tag_to_dirs"][tag] = dirs
        self.read_files = {}

    def run(self, tag):
        matches = sorted((self.path / "runs").glob("*_" + tag))
        if len(matches) != 1:
            raise ValueError(f"Expected one run for {tag}, found {len(matches)}")
        return matches[0]

    def rows(self, tag, filename="metrics.json"):
        p = self.run(tag) / filename
        raw = p.read_bytes()
        self.read_files[str(p.relative_to(self.path))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def verify(self):
        dirs = self.index["all_dirs"]
        actual = {p.name for p in (self.path / "runs").iterdir() if p.is_dir()}
        if set(dirs) != actual:
            raise ValueError("Run directories differ from INDEX.json")
        imported = "2026-08-04T0740_priormatch-pilot"
        if not (self.path / "runs" / imported / "provenance_import.json").is_file():
            raise ValueError("Missing disclosed pilot import record")
        missing = [
            d + "/" + n
            for d in dirs
            if d != imported
            for n in ["config.json", "metrics.json", "provenance.json"]
            if not (self.path / "runs" / d / n).is_file()
        ]
        if missing:
            raise ValueError(f"Missing records: {missing}")
        for tag, ds in self.index["tag_to_dirs"].items():
            if not set(ds) <= actual:
                raise ValueError(f"Unresolved index tag: {tag}")
        return {
            "run_directories": len(actual),
            "index_tags": len(self.index["tag_to_dirs"]),
            "imported_pilot_directories": 1,
            "missing_execution_logs": sum(
                not (self.path / "runs" / d / "log.txt").exists() for d in dirs if d != imported
            ),
        }


# The model order is shared by Table 1 and the exported summary.
SPREAD = [
    ("Mitra", "ask4-mitra-higgs-var", "ask3-mitra-magic-var", "dh-mitra-higgs", 8192),
    ("TabICLv2", "ask4-tabicl-higgs-var", "c7-tabicl-magic-var", "rh-tabicl-dh-higgs", 16384),
    ("TabPFN v2.5", "ask4-v25-higgs-var", "ask4-v25-magic-var", "dh-v25-higgs", 16384),
    ("TabPFN v3", "ask4-v3-higgs-var", "rh-v3-magic-var", "rh-v3-dh-higgs", 16384),
    ("TabPFN v1", "ask1-v1-var-higgs", "ask1-v1-var-magic", "rh-v1-dh-higgs", 16384),
    ("TabFM", "tfs-tabfm-higgs", "tfs-tabfm-magic", "rh-tabfm-dh-higgs", 16384),
    ("logistic regression", "ca-logreg-higgs", "ca-logreg-magic", "dh-logreg-higgs", 16384),
    (
        "logistic regression C=1e6",
        "rh-logreg-c1e6-higgs",
        "ma-c1e6-magic",
        "rh-logreg-c1e6-dh-higgs",
        16384,
    ),
]


def checked_spread(rows, lo, hi):
    import numpy as np

    cells = sorted([r for r in rows if lo <= r["n"] <= hi], key=lambda r: r["n"])
    expected = [2**i for i in range(int(np.log2(lo)), int(np.log2(hi)) + 1)]
    if [r["n"] for r in cells] != expected:
        raise ValueError(f"Missing or duplicate context sizes in {lo}--{hi}")
    for r in cells:
        mat = np.asarray(r["probs"], float)
        if mat.ndim != 2 or mat.shape[0] < 2 or not np.isfinite(mat).all():
            raise ValueError("Invalid probability matrix")
        if ((mat < 0) | (mat > 1)).any():
            raise ValueError("Probabilities outside [0,1]")
        if not np.isclose(mat.std(axis=0, ddof=1).mean(), r["sd_mean"], rtol=1e-9, atol=1e-12):
            raise ValueError(f"Spread mismatch at n={r['n']}")
    return cells


def spread_tables(bundle, out, B):
    scorer = module("dh_score")
    table = []
    for model, higgs, magic, disjoint, cap in SPREAD:
        for data, tag, lo, hi in [
            ("higgs", higgs, 64, 1024),
            ("magic", magic, 64, 1024),
            ("higgs disjoint", disjoint, 1024, cap),
        ]:
            cells = checked_spread(bundle.rows(tag), lo, hi)
            if data.endswith("disjoint"):
                scorer.check_disjoint(cells)
            fit = scorer.score_window(cells, lo, hi, B)
            if fit.get("inconclusive"):
                raise ValueError(f"Insufficient usable sizes: {tag}")
            table.append(
                dict(
                    model=model,
                    dataset=data,
                    run_tag=tag,
                    n_min=lo,
                    n_max=hi,
                    slope=fit["point"],
                    ci_low=fit["ci"][0],
                    ci_high=fit["ci"][1],
                    bootstrap_replicates=B,
                    paired_resampling=fit["paired_resampling"],
                    excluded_sizes=";".join(str(r["n"]) for r in cells if r.get("ratio", 3) < 3),
                )
            )
            print(
                f"{model}, {data}: {fit['point']:.6f} [{fit['ci'][0]:.6f}, {fit['ci'][1]:.6f}]",
                flush=True,
            )
    write_csv(out / "spread_summary.csv", table)


def spread_sensitivity(bundle, out, B):
    """Post-hoc deletion of context sizes, with support-only uncertainty."""
    scorer = module("dh_score")
    sensitivity = module("spread_leave_one_out")
    arms = [(model, tag, cap) for model, _, _, tag, cap in SPREAD]
    arms += [
        ("XGBoost", "ap-xgb-dh-higgs", 8192),
        ("sqrt(n)-NN", "ap-knnsqrt-dh-higgs", 16384),
    ]
    rows, details = [], []
    for model, tag, cap in arms:
        stored = bundle.rows(tag)
        cells = checked_spread(stored, 1024, cap)
        scorer.check_disjoint(cells)
        fits = sensitivity.leave_one_size_out(cells, 1024, cap, B, scorer)
        detail = dict(model=model, run_tag=tag, n_min=1024, n_max=cap, fits=fits)
        details.append(detail)
        for fit in fits:
            rows.append(dict(
                model=model, run_tag=tag, n_min=1024, n_max=cap,
                omitted_n=fit["omitted_n"] if fit["omitted_n"] is not None else "none",
                omitted_was_floor_excluded=fit["omitted_was_floor_excluded"],
                included_sizes=";".join(map(str, fit["included_sizes"])),
                excluded_sizes=";".join(map(str, fit["excluded_sizes"])),
                draw_counts=";".join(map(str, fit["draw_counts"])),
                queries=fit["query_count"], slope=fit.get("point"),
                ci_low=fit.get("ci", [None, None])[0],
                ci_high=fit.get("ci", [None, None])[1],
                difference_from_full=fit["difference_from_full"],
                paired_resampling=fit.get("paired_resampling"),
                bootstrap_replicates=B, bootstrap_seed=0,
                redrawn=fit.get("redrawn"), inconclusive=fit.get("inconclusive", False),
                uncertainty="support only; fixed queries", analysis="post hoc",
            ))
        omitted = [f for f in fits[1:] if not f.get("inconclusive")]
        print(f"{model}: omit-one slopes " + ", ".join(
            f"omit {f['omitted_n']}: {f['point']:.6f}" for f in omitted
        ), flush=True)
    write_csv(out / "spread_leave_one_out.csv", rows)
    (out / "spread_leave_one_out.tex").write_text(module("report_tables").sensitivity_tex(details))
    (out / "spread_leave_one_out.json").write_text(json.dumps(dict(
        analysis="Post-hoc finite-range context-size sensitivity",
        uncertainty="Support-only percentile intervals, conditional on fixed queries; no simultaneous coverage claim",
        convention="dh_score.score_window; mean query SD (ddof=1), log-log OLS, ratio >= 3; paired indices only when all retained draw counts agree, otherwise every size independent",
        bootstrap_replicates=B, bootstrap_seed=0,
        xgboost_scope="Only the published valid 1024--8192 fit is assessed. The 16384 and 32768 measurements fail the floor rule; no longer-window slope is supplied.",
        arms=details,
    ), indent=2) + "\n")


def fingerprint_tables(bundle, out):
    analysis = module("fingerprint_summary")
    influence = []
    for kind, tags in [
        ("mean pair (k=32)", ("t9l-arm0-inf-magic", "t9l-armA-inf-magic")),
        ("all-deletion pair maximum (k=n)", ("ask2-exact-v25-magic", "ask2-exact-v25A-magic")),
    ]:
        shipped, off = [bundle.rows(tag) for tag in tags]
        for scale, suffix in [("log-odds", ""), ("probability", "_p")]:
            statistic = ("Q_pair" if kind.startswith("mean") else "Q_pair_max") + suffix
            a, b = [analysis.influence_exponents(data, statistic) for data in (shipped, off)]
            av, ase = analysis.mean_se(a)
            bv, bse = analysis.mean_se(b)
            delta, dse = analysis.mean_se(b - a)
            influence.append(dict(
                dataset="magic", statistic=kind, scale=scale, n_min=64, n_max=512,
                seeds=len(a), shipped=av, shipped_SE=ase, fingerprint_off=bv,
                fingerprint_off_SE=bse, paired_difference=delta, paired_SE=dse,
                shipped_run=tags[0], fingerprint_off_run=tags[1],
            ))
    write_csv(out / "fingerprint_summary.csv", influence)
    datasets = module("defp_acc_score").DATASETS + ["higgs", "magic"]
    acc = []
    for dataset in datasets:
        tags = [f"dacc-{dataset}-{arm}" for arm in ("0", "A")]
        result = analysis.paired_accuracy(*[bundle.rows(tag) for tag in tags])
        acc.append(dict(dataset=dataset, shipped_run=tags[0], fingerprint_off_run=tags[1], **result))
    write_csv(out / "fingerprint_accuracy.csv", acc)
    pooled = analysis.pooled_accuracy(acc)
    (out / "fingerprint_accuracy_pooled.json").write_text(json.dumps(pooled, indent=2) + "\n")
    (out / "fingerprint_summary.tex").write_text(module("report_tables").fingerprint_tex(influence, pooled))
    print("Fingerprint-off minus shipped accuracy:", json.dumps(pooled), flush=True)


def accuracy_interval(row):
    import numpy as np
    from scipy.stats import t

    vals = np.array([x["acc"] for x in row["per_support"]], float)
    if len(vals) < 2:
        raise ValueError("At least two supports needed for an accuracy interval")
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1))
    half = float(t.ppf(0.975, len(vals) - 1) * sd / np.sqrt(len(vals)))
    if not np.isclose(mean, row["acc_mean"], rtol=1e-12):
        raise ValueError("Stored accuracy mean mismatch")
    if not np.allclose([mean - half, mean + half], row["acc_t95"], rtol=1e-10, atol=1e-12):
        raise ValueError("Stored accuracy interval mismatch")
    return mean, sd, mean - half, mean + half, len(vals)


def additional_tables(bundle, out):
    import numpy as np

    accuracy = []
    for model in [
        "v25",
        "v3",
        "tabicl",
        "tabfm",
        "mitra",
        "logreg",
        "logreg-c1e6",
        "knnsqrt",
        "xgb",
    ]:
        tag = "ap-acc-dh-" + model
        for r in bundle.rows(tag):
            mean, sd, lo, hi, count = accuracy_interval(r)
            accuracy.append(
                dict(
                    model=model,
                    run_tag=tag,
                    n=r["n"],
                    accuracy=mean,
                    sd=sd,
                    ci_low=lo,
                    ci_high=hi,
                    supports=count,
                    queries=r["n_query"],
                )
            )
    write_csv(out / "accuracy_summary.csv", accuracy)
    influence = []
    for tag in [
        "t9l-arm0-inf-magic",
        "t9l-armA-inf-magic",
        "ask2-exact-v25-magic",
        "ask2-exact-v25A-magic",
    ]:
        rows = [r for r in bundle.rows(tag) if 64 <= r["n"] <= 512]
        for stat in ["Q_mean", "Q_pair", "Q_pair_max"]:
            alphas = []
            for seed in sorted({r["seed"] for r in rows}):
                cells = sorted([r for r in rows if r["seed"] == seed], key=lambda r: r["n"])
                if [r["n"] for r in cells] != [64, 128, 256, 512]:
                    raise ValueError(f"Incomplete influence grid: {tag} seed {seed}")
                alphas.append(
                    -float(
                        np.polyfit(
                            np.log([r["n"] for r in cells]), np.log([r[stat] for r in cells]), 1
                        )[0]
                    )
                )
            influence.append(
                dict(
                    run_tag=tag,
                    statistic=stat,
                    scale="log-odds",
                    n_min=64,
                    n_max=512,
                    seeds=len(alphas),
                    alpha=float(np.mean(alphas)),
                    SE=float(np.std(alphas, ddof=1) / np.sqrt(len(alphas))),
                )
            )
    write_csv(out / "fingerprint_influence.csv", influence)
    controls = []
    for model in ["tabicl", "tabfm", "mitra", "tabpfn"]:
        tag = "control-validity-" + model
        for r in bundle.rows(tag):
            controls.append(
                dict(
                    model=model,
                    run_tag=tag,
                    **{
                        k: r[k]
                        for k in ["arm", "n", "label_flip_response", "acc", "median_abs_margin"]
                    },
                )
            )
    write_csv(out / "control_validity.csv", controls)


def figures(bundle, out):
    import numpy as np

    # Reuse the archived plotting functions with explicitly resolved input paths.
    sys.path.insert(0, str(EXP))
    import make_figures as mf

    mf.RUNS = str(bundle.path / "runs")
    mf.set_rc()
    for run in {mf.NOISEFLOOR_RUN, *mf.SPREAD_RUNS.values()}:
        path = bundle.path / "runs" / run / "metrics.json"
        bundle.read_files[str(path.relative_to(bundle.path))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    for name in ["k3b_quarantine/k3b_mitra.json", "k3_v1_abandoned/k3_mitra_higgs.json"]:
        path = EXP / name
        bundle.read_files["code/scripts/exp/" + name] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    original_save = mf.save

    def save_with_margins(fig, outdir, stem):
        if stem == "fig_spread":
            for legend in fig.legends:
                bounds = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
                legend.set_bbox_to_anchor((bounds.x0, bounds.y0 + 0.015), transform=fig.transFigure)
        return original_save(fig, outdir, stem)

    mf.save = save_with_margins
    mf.make_f3(mf.load_noisefloor(), str(out))
    # Replace rounded constants with the measured label-flip values.
    names = {"TabICLv2": "tabicl", "TabFM": "tabfm", "Mitra": "mitra", "TabPFN v2.5": "tabpfn"}
    groups = []
    for label, model in names.items():
        rows = bundle.rows("control-validity-" + model)
        groups.append(
            (
                label,
                {r["n"]: r["label_flip_response"] for r in rows if r["arm"] == "trained"},
                {r["n"]: r["label_flip_response"] for r in rows if r["arm"] != "trained"},
            )
        )
    mf.LABELFLIP = groups
    mf.make_f5(str(out))
    spread = {key: mf.load_spread(run) for key, run in mf.SPREAD_RUNS.items()}
    mf.make_f6(spread, str(out), height=mf.F6_HEIGHT, right_panel="anchors")
    import make_fig_spread_acc as fa

    map_sp = {
        "dh_v25_higgs.json": "dh-v25-higgs",
        "rh_v3_dh_higgs.json": "rh-v3-dh-higgs",
        "rh_tabicl_dh_higgs.json": "rh-tabicl-dh-higgs",
        "rh_tabfm_dh_higgs.json": "rh-tabfm-dh-higgs",
        "dh_logreg_higgs.json": "dh-logreg-higgs",
        "ap_xgb_dh_higgs.json": "ap-xgb-dh-higgs",
        "xgb_exact_dh_higgs.json": "xgb-exact-dh-higgs",
    }

    def spread_input(name):
        rows = sorted(
            [r for r in bundle.rows(map_sp[name]) if 1024 <= r["n"] <= 32768], key=lambda r: r["n"]
        )
        return (
            np.array([r["n"] for r in rows]),
            np.array([r["sd_mean"] for r in rows]),
            [r["n"] for r in rows if r.get("ratio", 3) < 3],
        )

    def accuracy_input(name):
        if name == "xgb_exact_accuracy.json":
            rows = bundle.rows("xgb-exact-dh-higgs", "accuracy.json")
        else:
            tag = name.removesuffix(".json").replace("_", "-")
            rows = bundle.rows(tag)
        ans = []
        for r in sorted(rows, key=lambda r: r["n"]):
            if 1024 <= r["n"] <= 32768:
                mean, sd, lo, hi, count = accuracy_interval(r)
                ans.append((r["n"], mean, lo, hi, count, r["n_query"]))
        return ans

    fa.spread = spread_input
    fa.accuracy = accuracy_input
    historical_series = list(fa.SERIES)
    fa.SERIES = [row if row[0] != "XGBoost" else
                 ("XGBoost exact-tree", "xgb_exact_dh_higgs.json", "xgb_exact_accuracy.json", "XGBoost", "classical")
                 for row in historical_series]
    old_argv = sys.argv
    sys.argv = ["make_fig_spread_acc", "--outdir", str(out), "--height", "2.25"]
    try:
        fa.main()
        fa.SERIES = [row if row[0] != "XGBoost" else
                     ("XGBoost histogram", *row[1:]) for row in historical_series]
        sys.argv = ["make_fig_spread_acc", "--outdir", str(out), "--height", "2.25", "--stem", "fig_histogram_spread_acc"]
        fa.main()
    finally:
        sys.argv = old_argv
    (out / "FIGURE_NOTES.txt").write_text(
        "Figure 1 uses the separately registered XGBoost exact-tree configuration (3.2.0, CPU, 100 trees, depth 4, learning rate 0.1). The appendix histogram figure preserves the original arm including hollow, disconnected 16,384 and 32,768 spread points. Both use 95% t intervals across eight support-level accuracies conditional on 2,000 fixed queries. No checkpoint-versus-XGBoost accuracy significance claim is made. Label-flip curves use stored values.\n"
    )


def smoke():
    import numpy as np

    # An exactly solvable example: deleting from a scalar sample mean.
    sys.path.insert(0, str(EXP))
    from _pairstat import pair_stats

    values = np.array([0.0, 1.0, 2.0, 3.0])
    deleted = (values.sum() - values) / (len(values) - 1)
    result = pair_stats(deleted[:, None], np.array([values.mean()]))
    assert np.isclose(result["Q_mean"], 1 / 3)
    assert np.isclose(result["Q_pair"], 5 / 9)
    assert np.isclose(result["Q_pair_max"], 1)
    reported = {name: result[name] for name in ["Q_mean", "Q_pair", "Q_pair_max"]}
    print(json.dumps({"example": "single-query sample mean", "n": 4, **reported}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "verify", "tables", "sensitivity", "figures", "all"])
    parser.add_argument("--bundle", type=Path, default=ROOT.parent / "runref_bundle")
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced")
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10000,
        help="Use 10000 for reported intervals; smaller values are development checks only",
    )
    a = parser.parse_args()
    if a.command == "smoke":
        smoke()
        return
    if a.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    bundle = Bundle(a.bundle)
    report = bundle.verify()
    print(json.dumps(report), flush=True)
    if a.command == "verify":
        return
    out = a.out.resolve()
    if (
        out == bundle.path
        or bundle.path in out.parents
        or out == ROOT
        or out == EXP
        or EXP in out.parents
    ):
        parser.error("Output must not overwrite the release or input records")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".matplotlib"))
    if a.command in ["tables", "all"]:
        spread_tables(bundle, out, a.bootstrap)
        additional_tables(bundle, out)
        fingerprint_tables(bundle, out)
        module("xgb_exact_analysis").analyze(bundle, out, a.bootstrap)
        module("classical_all_deletion_analysis").analyze(bundle, out)
    if a.command in ["sensitivity", "all"]:
        spread_sensitivity(bundle, out, a.bootstrap)
    if a.command in ["figures", "all"]:
        figures(bundle, out)
    report.update(
        command=a.command, bootstrap_replicates=a.bootstrap, input_sha256=bundle.read_files
    )
    (out / "reproduction_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
