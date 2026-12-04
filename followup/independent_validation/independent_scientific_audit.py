#!/usr/bin/env python3
"""Independent stored-evidence audit; no analysis-module imports or model calls.

Explicit deletion-pair enumeration, least-squares fits with an intercept, SciPy
t tests, a separately implemented Holm procedure, and literal bootstrap row
resampling provide calculation paths distinct from the production analyzers.
Expected numerical results are read only after corresponding estimates exist.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

SIZES = (64, 128, 256, 512)
ARMS = ("0", "A", "D", "B")
DATASETS = ("higgs", "magic")
STATS = ("mean_pair", "sampled_pair_max", "position_clean_base_delete_mean")
SCALES = ("probability", "margin")
SPREAD = [
    ("Mitra", "ask4-mitra-higgs-var", "ask3-mitra-magic-var", "dh-mitra-higgs", 8192),
    ("TabICLv2", "ask4-tabicl-higgs-var", "c7-tabicl-magic-var", "rh-tabicl-dh-higgs", 16384),
    ("TabPFN v2.5", "ask4-v25-higgs-var", "ask4-v25-magic-var", "dh-v25-higgs", 16384),
    ("TabPFN v3", "ask4-v3-higgs-var", "rh-v3-magic-var", "rh-v3-dh-higgs", 16384),
    ("TabPFN v1", "ask1-v1-var-higgs", "ask1-v1-var-magic", "rh-v1-dh-higgs", 16384),
    ("TabFM", "tfs-tabfm-higgs", "tfs-tabfm-magic", "rh-tabfm-dh-higgs", 16384),
    ("logistic regression", "ca-logreg-higgs", "ca-logreg-magic", "dh-logreg-higgs", 16384),
    ("logistic regression C=1e6", "rh-logreg-c1e6-higgs", "ma-c1e6-magic", "rh-logreg-c1e6-dh-higgs", 16384),
]
ROBUST = [
    ("TabPFN v2.5", "dh-v25-higgs", "ap-acc-dh-v25"),
    ("TabPFN v3", "rh-v3-dh-higgs", "ap-acc-dh-v3"),
    ("TabICLv2", "rh-tabicl-dh-higgs", "ap-acc-dh-tabicl"),
    ("TabFM", "rh-tabfm-dh-higgs", "ap-acc-dh-tabfm"),
    ("logistic regression", "dh-logreg-higgs", "ap-acc-dh-logreg"),
    ("exact-tree XGBoost", "xgb-exact-dh-higgs", "xgb-exact-dh-higgs"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(x, y, context):
    if not np.allclose(x, y, rtol=2e-10, atol=2e-12):
        raise AssertionError(f"{context}: recomputed {x!r} != reported {y!r}")


def fit(ns, values):
    if np.any(np.asarray(values) <= 0):
        raise ValueError("No log fit for nonpositive observations")
    design = np.column_stack([np.ones(len(ns)), np.log(ns)])
    return float(np.linalg.lstsq(design, np.log(values), rcond=None)[0][1])


def inference(values):
    values = np.array(values, dtype=float)
    se = float(stats.sem(values))
    mean = float(np.mean(values))
    result = dict(mean=mean, se=se, n_seed=len(values), df=len(values)-1)
    if se == 0:
        result.update(t=None, ci95_low=None, ci95_high=None, p_two_sided=None)
    else:
        test = stats.ttest_1samp(values, popmean=0)
        ci = test.confidence_interval(confidence_level=.95)
        result.update(t=float(test.statistic), p_two_sided=float(test.pvalue),
                      ci95_low=float(ci.low), ci95_high=float(ci.high))
    return result


def compare_inference(computed, reported, context):
    for k, value in computed.items():
        if value is None:
            assert reported[k] is None, (context, k)
        else:
            close(value, reported[k], (context, k))


def odds(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1-1e-12)
    return np.log(p[..., 1]) - np.log(p[..., 0])


def common_query(source, hashes):
    root = source / "followup/common_query/gpu"
    cells, values, quality, diagnostic, call_count = {}, {}, {}, [], 0
    archived_calls = set()
    for path in sorted((root / "evidence/gpu-runs").rglob("cell.npz")):
        meta = json.loads(path.with_name("metadata.json").read_text())
        key = (meta["dataset"], meta["n"], meta["seed"], meta["arm"])
        assert key not in cells and meta["cell_status"] == "complete"
        assert sha(path) == meta["cell_npz_sha256"]
        hashes[str(path.relative_to(source.parent))] = sha(path)
        with np.load(path, allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        cells[key] = a
        d, n, seed, arm = key
        assert a["deletion_probabilities"].shape == (32, 50, 2)
        assert a["reordered_base_probabilities"].shape == (32, 50, 2)
        assert a["X_support"].shape[0] == n
        assert a["X_query"].shape[0] == 50
        assert np.array_equal(a["query_indices"], np.arange(50))
        assert len(np.unique(a["support_original_row_ids"])) == n
        assert len(np.unique(a["query_original_row_ids"])) == 50
        assert not np.intersect1d(a["support_original_row_ids"], a["query_original_row_ids"]).size
        assert len(np.unique(a["deletion_indices"])) == 32
        for deleted, keep in zip(a["deletion_indices"], a["keep_indices"]):
            assert 0 <= deleted < n
            assert np.array_equal(keep, np.array([i for i in range(n) if i != deleted]))
        for prefix in ("base", "base_repeat", "reordered_base", "deletion"):
            p = a[prefix+"_probabilities"]
            assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            assert np.allclose(p.sum(axis=-1), 1, atol=2e-6, rtol=0)
            close(odds(p), a[prefix+"_margins"], (key, prefix, "log odds"))
        assert np.array_equal(a["base_probabilities"], a["base_repeat_probabilities"])
        for scale in SCALES:
            delete = a["deletion_probabilities"][..., 1].astype(float) if scale == "probability" else odds(a["deletion_probabilities"])
            base = a["reordered_base_probabilities"][..., 1].astype(float) if scale == "probability" else odds(a["reordered_base_probabilities"])
            # Enumerate all C(32,2) differences, without the sorted-sum identity.
            differences = np.array([np.abs(delete[i]-delete[j]) for i,j in itertools.combinations(range(32), 2)])
            assert differences.shape == (496, 50)
            values[key+(scale, "mean_pair")] = float(differences.mean())
            values[key+(scale, "sampled_pair_max")] = float(differences.max(axis=0).mean())
            values[key+(scale, "position_clean_base_delete_mean")] = float(np.abs(delete-base).mean())
        p, y = a["base_probabilities"].astype(float), a["y_query"].astype(int)
        quality[key] = dict(accuracy=float(np.mean(np.argmax(p,axis=1)==y)),
                           log_loss=float(np.mean(-np.log(np.clip(p[np.arange(50),y],1e-12,1-1e-12)))),
                           brier=float(np.mean((p[:,1]-y)**2)))
        attempt = path.parent/meta["attempt"]
        ledger = [json.loads(s) for s in (attempt/"calls.jsonl").read_text().splitlines()]
        expected_labels = {"base", "base_repeat"} | {f"{t}_{i:02d}" for t in ("delete", "reordered_base") for i in range(32)}
        assert len(ledger) == 66 and {r["call"] for r in ledger} == expected_labels
        indexed_calls = {attempt/r["prediction_file"] for r in ledger}
        assert len(indexed_calls) == 66
        assert indexed_calls == set((attempt/"calls").glob("*.npz"))
        assert not archived_calls.intersection(indexed_calls)
        archived_calls.update(indexed_calls)
        traces = {}
        for row in ledger:
            cp = attempt/row["prediction_file"]
            hashes[str(cp.relative_to(source.parent))] = sha(cp)
            assert row["sha256"] == hashes[str(cp.relative_to(source.parent))]
            assert row["call_status"] == "complete"
            with np.load(cp, allow_pickle=False) as z:
                c = {k:z[k] for k in z.files}
            label = row["call"]
            if label in ("base", "base_repeat"):
                p, m = a[label+"_probabilities"], a[label+"_margins"]
            else:
                typ, ix = label.rsplit("_",1)
                typ = "deletion" if typ == "delete" else typ
                p, m = a[typ+"_probabilities"][int(ix)], a[typ+"_margins"][int(ix)]
            assert np.array_equal(p,c["probabilities"]) and np.array_equal(m,c["margins"])
            if n == 256 and seed == 0:
                traces[label] = c
            call_count += 1
        if traces:
            retained, query_same, cpu_same = [], [], []
            for i, keep in enumerate(a["keep_indices"]):
                base, deleted = traces["base"], traces[f"delete_{i:02d}"]
                cpu_same.append(np.array_equal(base["cpu_pipeline_support_0"][keep],deleted["cpu_pipeline_support_0"]))
                if arm == "A":
                    assert not any(s.startswith("fingerprint_values_") for s in deleted)
                else:
                    retained.append(float(np.mean(np.all(base["fingerprint_values_0"][keep] == deleted["fingerprint_values_0"],axis=1))))
                    query_same.append(np.array_equal(base["fingerprint_values_1"],deleted["fingerprint_values_1"]))
            if arm == "D":
                assert min(retained) == 1 and all(query_same) and all(cpu_same)
            diagnostic.append(dict(dataset=d,arm=arm,retained_fingerprint_equal_fraction_min=min(retained) if retained else None,
                                   retained_fingerprint_equal_fraction_max=max(retained) if retained else None,
                                   query_exact_deletions=int(sum(query_same)),retained_cpu_exact_deletions=int(sum(cpu_same))))
    expected = set(itertools.product(DATASETS,SIZES,range(6),ARMS))
    assert set(cells) == expected and call_count == 12672
    run_root = root/"evidence/gpu-runs"
    cell_files = set(run_root.rglob("cell.npz"))
    design_files = set(run_root.rglob("design.npz")) | set(run_root.glob("worker*/designs/*/*.npz"))
    assert set(run_root.rglob("*.npz")) == archived_calls | cell_files | design_files
    assert len(design_files) == 384
    fields = ("X_support","y_support","support_indices","support_original_row_ids","X_query","y_query","query_indices","query_original_row_ids","deletion_indices","keep_indices")
    for d in DATASETS:
        qref = cells[d,64,0,"0"]
        for n, seed, arm in itertools.product(SIZES,range(6),ARMS):
            a, ref = cells[d,n,seed,arm], cells[d,n,seed,"0"]
            for f in fields:
                assert np.array_equal(a[f],ref[f]), (d,n,seed,arm,f)
            for f in ("X_query","y_query","query_indices","query_original_row_ids"):
                assert np.array_equal(a[f],qref[f]), (d,n,seed,arm,f)
            if arm in ("D","B"):
                assert np.array_equal(a["base_probabilities"],ref["base_probabilities"])
    exponents = {}
    for d, arm, seed, scale, stat in itertools.product(DATASETS,ARMS,range(6),SCALES,STATS):
        exponents[d,arm,seed,scale,stat] = -fit(SIZES,[values[d,n,seed,arm,scale,stat] for n in SIZES])
    seedquality = {(d,arm,seed,metric): float(np.mean([quality[d,n,seed,arm][metric] for n in SIZES]))
                   for d,arm,seed,metric in itertools.product(DATASETS,ARMS,range(6),("accuracy","log_loss","brier"))}
    primary = []
    for d,scale in itertools.product(DATASETS,SCALES):
        delta = [exponents[d,"A",s,scale,"mean_pair"]-exponents[d,"0",s,scale,"mean_pair"] for s in range(6)]
        primary.append(dict(dataset=d,scale=scale,**inference(delta)))
    running = 0.
    for rank, index in enumerate(sorted(range(4),key=lambda i:primary[i]["p_two_sided"])):
        running = max(running,min(1.,(4-rank)*primary[index]["p_two_sided"]))
        primary[index]["p_holm"] = running
    # These reference outputs never enter the calculations above.
    expected_analysis = json.loads((root/"analysis/analysis.json").read_text())
    for r in expected_analysis["cell_statistics"]:
        key = tuple(r[f] for f in ("dataset","n","seed","arm","scale","statistic"))
        close(values[key],r["value"],key)
    for r in expected_analysis["cell_quality"]:
        key = tuple(r[f] for f in ("dataset","n","seed","arm"))
        for metric in ("accuracy","log_loss","brier"):
            close(quality[key][metric],r[metric],(key,metric))
    for r in expected_analysis["per_seed_exponents"]:
        key = tuple(r[f] for f in ("dataset","arm","seed","scale","statistic"))
        close(exponents[key],r["exponent"],key)
    for r in expected_analysis["exponent_summaries"]:
        series = [exponents[r["dataset"],r["arm"],s,r["scale"],r["statistic"]] for s in range(6)]
        compare_inference(inference(series),r,"exponent summary")
    for r in expected_analysis["primary_tests"]+expected_analysis["exploratory_contrasts"]:
        d,arm,scale,stat = (r[k] for k in ("dataset","arm_minus_0","scale","statistic"))
        series = [exponents[d,arm,s,scale,stat]-exponents[d,"0",s,scale,stat] for s in range(6)]
        compare_inference(inference(series),r,(d,arm,scale,stat))
    for r in expected_analysis["primary_tests"]:
        got = next(g for g in primary if g["dataset"]==r["dataset"] and g["scale"]==r["scale"])
        close(got["p_holm"],r["p_holm"],"Holm")
    for r in expected_analysis["exploratory_quality_contrasts"]:
        d,arm,metric = (r[k] for k in ("dataset","arm_minus_0","metric"))
        delta = [seedquality[d,arm,s,metric]-seedquality[d,"0",s,metric] for s in range(6)]
        compare_inference(inference(delta),r,(d,arm,metric))
    print(f"Common-query: {len(cells)} cells, {call_count} raw call archives, all estimates/contrasts agree",flush=True)
    return dict(cells=len(cells),calls=call_count,design_npz_files=len(design_files),unindexed_npz_files=0,
                statistics_checked=len(values),exponents_checked=len(exponents),
                primary=primary,diagnostics=diagnostic,scope="Six support seeds, fixed 50 queries per dataset; ordinary t intervals, four primary Holm tests only.")


def direct_bootstrap(mats, ns, B, paired=False, joint=True):
    """Literal repeated-row sample SDs; no frequency-weight moment shortcut."""
    srng, qrng = np.random.default_rng(0), np.random.default_rng(1001)
    q = mats[0].shape[1]
    design = np.column_stack([np.ones(len(ns)),np.log(ns)])
    operator = np.linalg.pinv(design)[1]
    support, combined, rejected = [], [], 0
    while len(support)<B:
        if paired:
            ix = srng.integers(len(mats[0]),size=len(mats[0]))
            indices = [ix]*len(mats)
        else:
            indices = [srng.integers(len(m),size=len(m)) for m in mats]
        qi = qrng.integers(q,size=q)
        # Each resampled prediction matrix is formed explicitly.
        sds = [np.std(m[ix,:],axis=0,ddof=1) for m,ix in zip(mats,indices)]
        sv = np.array([s.mean() for s in sds])
        jv = np.array([s[qi].mean() for s in sds])
        if np.any(sv<=0) or np.any(jv<=0):
            rejected += 1
            continue
        support.append(float(np.log(sv)@operator))
        combined.append(float(np.log(jv)@operator))
    return np.array(support),np.array(combined),rejected


def spread_audit(package, hashes, B):
    source,bundle = package/"tabular_influence_audit",package/"runref_bundle"
    def rows(tag, filename="metrics.json"):
        paths = list((bundle/"runs").glob("*_"+tag+"/"+filename))
        assert len(paths)==1,(tag,paths)
        path = paths[0]
        hashes[str(path.relative_to(package))] = sha(path)
        return json.loads(path.read_text())
    principal = []
    for model,higgs,magic,disjoint,cap in SPREAD:
        for dataset,tag,lo,hi in (("higgs",higgs,64,1024),("magic",magic,64,1024),("higgs disjoint",disjoint,1024,cap)):
            rr = sorted([r for r in rows(tag) if lo<=r["n"]<=hi],key=lambda r:r["n"])
            assert [r["n"] for r in rr] == [2**i for i in range(int(np.log2(lo)),int(np.log2(hi))+1)]
            vv=[]
            for r in rr:
                p = np.asarray(r["probs"],float)
                v = float(np.std(p,axis=0,ddof=1).mean())
                close(v,r["sd_mean"],(tag,r["n"]))
                assert r.get("ratio",3)>=3
                if dataset.endswith("disjoint"):
                    supports = np.asarray(r["support_indices"])
                    assert supports.shape==(len(p),r["n"])
                    assert np.unique(supports).size==supports.size
                vv.append(v)
            principal.append(dict(model=model,dataset=dataset,run_tag=tag,slope=fit([r["n"] for r in rr],vv)))
    report = list(csv.DictReader((source/"expected_results/spread_summary.csv").open()))
    for got in principal:
        expected = next(r for r in report if r["run_tag"]==got["run_tag"])
        close(got["slope"],float(expected["slope"]),(got["run_tag"],"slope"))
    print("Spread: 24 principal table slopes agree with raw probability matrices",flush=True)
    sensitivity = []
    ns=[1024,2048,4096,8192,16384]
    for model,maintag,acctag in ROBUST:
        for role,tag,filename,q in (("main50",maintag,"metrics.json",50),("accuracy2000",acctag,"accuracy.json" if "xgb-exact" in acctag else "metrics.json",2000)):
            rr={r["n"]:r for r in rows(tag,filename)}
            rr=[rr[n] for n in ns]
            mats=[np.asarray(r["probs"],float) for r in rr]
            for n,r,m in zip(ns,rr,mats):
                assert m.shape==(r["reps"],q)
                supports=np.asarray(r["support_indices"])
                assert supports.shape==(len(m),n) and supports.size==np.unique(supports).size
                if role=="main50":
                    assert r["ratio"]>=3
            point=fit(ns,[np.std(m,axis=0,ddof=1).mean() for m in mats])
            modes=("legacy_count_rule","independent_each_size") if role=="main50" else ("independent_each_size",)
            for mode in modes:
                paired = mode=="legacy_count_rule" and len({len(m) for m in mats})==1
                support,joint,rejected=direct_bootstrap(mats,ns,B,paired)
                for kind,samples in (("support_only",support),("joint_query_support",joint)):
                    ci=np.quantile(samples,[.025,.975])
                    sensitivity.append(dict(model=model,matrix_source=role,support_resampling=mode,uncertainty=kind,
                                             slope=point,ci95_low=float(ci[0]),ci95_high=float(ci[1]),B=B,rejected_degenerate=rejected))
            print(f"Spread direct bootstrap: {model} {role}, B={B}",flush=True)
    expected=list(csv.DictReader((source/"followup/robustness/spread_sensitivity.csv").open()))
    for got in sensitivity:
        key=("model","matrix_source","support_resampling","uncertainty")
        r=next(r for r in expected if all(r[k]==got[k] for k in key))
        for f in ("slope","ci95_low","ci95_high"):
            close(got[f],float(r[f]),(got["model"],got["matrix_source"],got["uncertainty"],f))
        assert got["rejected_degenerate"]==int(r["rejected_degenerate"])
    return dict(principal_slopes=principal,bootstrap=sensitivity,
                scope="Percentile sensitivity intervals, no population-coverage or simultaneous-coverage guarantee; literal row resampling, one query draw shared across sizes.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", "--package", dest="package", type=Path,
                    default=Path(__file__).resolve().parents[3],
                    help="Extracted supplementary root containing runref_bundle and tabular_influence_audit")
    ap.add_argument("--out",type=Path,
                    default=Path(__file__).resolve().parents[2]/"reproduced/independent_validation/independent-scientific-audit.json")
    ap.add_argument("--bootstrap",type=int,default=10000)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    hashes={}
    result=dict(status="running",python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,script_sha256=sha(Path(__file__)))
    result["common_query"]=common_query(args.package/"tabular_influence_audit",hashes)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    result["spread"]=spread_audit(args.package,hashes,args.bootstrap)
    result.update(status="pass",input_sha256=hashes)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(f"PASS: independent audit written to {args.out}",flush=True)


if __name__=="__main__":
    main()
