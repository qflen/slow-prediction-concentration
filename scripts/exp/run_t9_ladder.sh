#!/bin/bash
# T9 preprocessing-channel ladder queue (serial, CPU-only).
# Registration: registrations/preregister_t9_ladder_2026-08-05.md
# Runner committed before launch; scored same day
# as registered cell counts complete.
cd <REPO_ROOT>
set -a; . ./.env 2>/dev/null; set +a
PY=.venv-tabpfn/bin/python
NS4="64 128 256 512"
NSE="64 128 256 512 1024 2048"
NSV="64 128 256 512 1024"
SEEDS="0 1 2 3 4 5"

for ARM in 0 A B C D; do
  case $ARM in
    0|A) NS="$NSE";;   # arms 0/A cover the K13-extended grid of the caveated cells
    *)   NS="$NS4";;   # arms B/C/D attribute mechanism on the production window
  esac
  for DS in higgs magic; do
    echo "=== arm $ARM influence $DS (ns: $NS) ==="
    PYTHONPATH=. $PY scripts/exp/influence_decay_tabpfn.py --dataset $DS --ns $NS \
      --k 32 --n-query 50 --seeds $SEEDS --position-clean --device cpu --t9-arm $ARM \
      --out scripts/exp/t9l_arm${ARM}_inf_${DS}.json --tag t9l-arm${ARM}-inf-${DS} \
      || echo "T9L_ARM${ARM}_INF_${DS}_FAILED"
    echo "=== arm $ARM variance $DS (K10c grid) ==="
    PYTHONPATH=. $PY scripts/exp/k10b_tabpfn.py --dataset $DS --ns $NSV \
      --reps 48 --order-reps 8 --n-query 50 --device cpu --t9-arm $ARM \
      --out scripts/exp/t9l_arm${ARM}_var_${DS}.json --tag t9l-arm${ARM}-var-${DS} \
      || echo "T9L_ARM${ARM}_VAR_${DS}_FAILED"
    echo "=== arm $ARM order probe $DS ==="
    PYTHONPATH=. $PY scripts/exp/t9_order_probe.py --dataset $DS --ns 256 1024 \
      --device cpu --t9-arm $ARM \
      --out scripts/exp/t9l_arm${ARM}_probe_${DS}.json --tag t9l-arm${ARM}-probe-${DS} \
      || echo "T9L_ARM${ARM}_PROBE_${DS}_FAILED"
  done
done

echo "=== materializing run dirs ==="
for ARM in 0 A B C D; do for DS in higgs magic; do
  for KIND in inf var probe; do
    case $KIND in
      inf)   SCRIPT=scripts/exp/influence_decay_tabpfn.py;;
      var)   SCRIPT=scripts/exp/k10b_tabpfn.py;;
      probe) SCRIPT=scripts/exp/t9_order_probe.py;;
    esac
    PYTHONPATH=. $PY scripts/exp/make_run_manifest.py \
      --json scripts/exp/t9l_arm${ARM}_${KIND}_${DS}.json \
      --tag t9l-arm${ARM}-${KIND}-${DS} --script $SCRIPT \
      --note "T9 ladder arm ${ARM} ${KIND} ${DS}, preregister_t9_ladder_2026-08-05.md" \
      || echo "MANIFEST_${ARM}_${KIND}_${DS}_FAILED"
  done
done; done
echo "T9_LADDER_ALL_DONE"
