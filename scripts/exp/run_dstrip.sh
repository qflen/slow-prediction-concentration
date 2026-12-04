#!/bin/bash
# Defingerprinted strip twin (FINGERPRINT_FEATURE=False via
# --t9-arm A), all 12 registered strip datasets, SAME protocol row as the
# shipped strip (ns 64-512, k=32, 6 seeds, n_query 50, cpu, v2.5 default).
# Registration: registrations/preregister_c5_striptwin_2026-08-11.md
# (GO addendum 2026-08-15). Scheme REUSE, no re-probe: the shipped probe
# artifact re-decides the scheme under the registered rule and anything
# other than B fails that dataset loudly (all 12 shipped rows are B).
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PY=.venv-tabpfn/bin/python

echo "REGISTRATION_SHA256=$(shasum -a 256 registrations/preregister_c5_striptwin_2026-08-11.md | cut -d' ' -f1)"
echo "QUEUE_START=$(date '+%Y-%m-%dT%H:%M:%S')"

DATASETS="electricity jm1 phoneme churn wilt credit_gmsc covertype_b pol eye_movements house_16h miniboone numerai"

for DS in $DATASETS; do
  T0=$(date +%s)
  if [ "$DS" = "electricity" ]; then
    PROBE=scripts/exp/pilot_electricity_probe.json
  else
    PROBE=scripts/exp/strip_${DS}_probe.json
  fi
  SCHEME=$($PY - <<EOF
import json
rows = json.load(open("$PROBE"))
assert len(rows) == 2, f"shipped probe has {len(rows)} rows, expected 2"
print("B" if any(r["order_std_max"] > 1e-4 for r in rows) else "A")
EOF
)
  echo "SCHEME_REUSED_${DS}=$SCHEME"
  if [ "$SCHEME" != "B" ]; then
    echo "DSTRIP_${DS}_SCHEME_NOT_B_FAILED"; continue
  fi
  rm -f scripts/exp/dstrip_${DS}_inf.json
  echo "=== dstrip influence: $DS (scheme B, t9 arm A) ==="
  PYTHONPATH=. $PY scripts/exp/influence_decay_tabpfn.py --dataset $DS \
    --ns 64 128 256 512 --k 32 --n-query 50 --seeds 0 1 2 3 4 5 \
    --position-clean --t9-arm A --device cpu \
    --out scripts/exp/dstrip_${DS}_inf.json --tag dstrip-${DS}-inf \
    || { echo "DSTRIP_${DS}_INF_FAILED"; continue; }
  T1=$(date +%s)
  echo "DSTRIP_${DS}_WALL_S=$((T1-T0))"
  PYTHONPATH=. $PY scripts/exp/make_run_manifest.py \
    --json scripts/exp/dstrip_${DS}_inf.json --tag dstrip-${DS}-inf \
    --script scripts/exp/influence_decay_tabpfn.py \
    --note "P4 defingerprinted strip twin ${DS}, preregister_c5_striptwin_2026-08-11.md (GO addendum 2026-08-15)" \
    || echo "MANIFEST_${DS}_FAILED"
done
echo "DSTRIP_ALL_DONE"
