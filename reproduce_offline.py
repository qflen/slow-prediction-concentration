#!/usr/bin/env python3
"""Run the complete stored-result workflow, without downloads or model inference."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path('../runref_bundle'))
    parser.add_argument('--out', type=Path, default=Path('reproduced'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    bundle, out = args.bundle.resolve(), args.out.resolve()
    if sys.version_info[:2] != (3, 12):
        parser.error('The pinned offline workflow supports CPython 3.12.x.')
    if not (bundle / 'INDEX.json').is_file():
        parser.error('Extract the historical evidence with ../unpack_evidence.py first.')
    if out.exists():
        parser.error('--out must be a new directory; previous results are preserved.')
    out.mkdir(parents=True)
    b, o = str(bundle), str(out)
    cq = 'followup/common_query/gpu/code/'
    commands = [
        ['check_release.py', '--hashes', '.'],
        ['reproduce.py', 'smoke'],
        ['reproduce.py', 'verify', '--bundle', b],
        ['reproduce.py', 'all', '--bundle', b, '--out', o, '--bootstrap', '10000'],
        *[[f'followup/evidence_audit/{name}.py', '--bundle', b,
           '--out', str(out / 'evidence_audit')] for name in ['audit', 'inventory', 'headline']],
        ['followup/robustness/analyze.py', '--bundle', b, '--out', str(out / 'robustness')],
        ['followup/manuscript_assets/make_assets.py', '--bundle', b,
         '--out', str(out / 'manuscript_assets')],
        [cq + 'analyze_common_query.py', '--input', 'followup/common_query/gpu/evidence/gpu-runs',
         '--out', str(out / 'common_query')],
        [cq + 'verify_gpu_evidence.py', '--input', 'followup/common_query/gpu/evidence',
         '--out', str(out / 'common_query/independent-verification.json')],
        [cq + 'verify_prediction_records.py', '--runs', 'followup/common_query/gpu/evidence/gpu-runs',
         '--out', str(out / 'common_query/prediction_record_verification.json')],
        [cq + 'make_paper_tables.py', '--analysis', str(out / 'common_query/analysis.json'),
         '--out', str(out / 'common_query/tables')],
        ['followup/independent_validation/independent_scientific_audit.py',
         '--root', '..',
         '--out', str(out / 'independent_validation/independent-scientific-audit.json')],
        *[['-m', 'unittest', 'discover', '-s', folder, '-p', name, '-v'] for folder, name in [
            (cq, 'test_common_analysis.py'), ('tests', 'test_reproduction.py'),
            ('tests', 'test_spread_sensitivity.py'), ('followup/robustness', 'test_analyze.py'),
            ('tests', 'test_verify_results.py')]],
        ['verify_results.py', '--bundle', b, '--out', o],
    ]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(out / '.matplotlib'))
    receipt = {'python': platform.python_version(), 'platform': platform.platform(),
               'scope': 'Stored evidence only; no model inference.', 'commands': [], 'passed': False}
    for i, command in enumerate(commands, 1):
        print(f'[{i}/{len(commands)}] {command[0]}', flush=True)
        start = time.monotonic()
        log = out / f'workflow-{i:02}.log'
        with log.open('w') as stream:
            result = subprocess.run([sys.executable, *command], cwd=root, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        # Use stable aliases in receipts for machine-specific absolute paths.
        display = [x.replace(str(bundle), '<bundle>').replace(str(out), '<out>') for x in command]
        receipt['commands'].append({'command': ['python', *display], 'exit_code': result.returncode,
                                    'elapsed_seconds': round(time.monotonic() - start, 3),
                                    'log': log.name})
        (out / 'workflow_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        if result.returncode:
            print(log.read_text()[-6000:], file=sys.stderr)
            raise SystemExit(result.returncode)
    receipt['passed'] = True
    (out / 'workflow_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('PASS: complete offline reproduction, tests, independent audit, and result verification.')


if __name__ == '__main__':
    main()
