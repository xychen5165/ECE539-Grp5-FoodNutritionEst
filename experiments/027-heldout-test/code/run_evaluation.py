"""Run the frozen test stages in a fresh directory and preserve every log."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from common import EXPERIMENT, ROOT, protocol, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['run-root', 'sam', 'decoder', 'metadata', 'b11-dir', 'b18-dir', 'clip-cache']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=False)
    audit = args.run_root / 'audit'
    audit.mkdir()
    p = protocol()
    frozen = json.loads((EXPERIMENT / 'frozen_source_manifest.json').read_text())
    for relative, digest in frozen['source_sha256'].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError('Frozen evaluation source changed: ' + relative)
    protected = {str(args.sam): p['images']['official_sam_sha256'], str(args.decoder): p['images']['decoder_sha256'],
                 str(args.clip_cache / 'ViT-B-16.pt'): p['images']['clip_base_sha256']}
    for kind, directory in [('B11', args.b11_dir), ('B18', args.b18_dir)]:
        for seed in [0, 1, 2]:
            protected[str(directory / f'seed{seed}.pt')] = p['checkpoint_sha256'][f'{kind}/seed{seed}']
    for path, expected in protected.items():
        if sha256(path) != expected:
            raise ValueError('Protected weight differs before test: ' + path)
    code = EXPERIMENT / 'code'
    inputs, neural, system, figures = [args.run_root / name for name in ['inputs', 'neural', 'system', 'figures']]
    def command(script, *items):
        return [sys.executable, '-u', str(code / script), *map(str, items)]
    steps = [
        ('prepare-test-inputs', command('prepare_inputs.py', 'test', '--sam', args.sam, '--decoder', args.decoder,
          '--metadata', args.metadata, '--b18-checkpoint', args.b18_dir / 'seed0.pt', '--output', inputs)),
        ('test-neural-inference', command('evaluate_heldout.py', '--mode', 'test', '--manifest', inputs / 'test_manifest.json',
          '--b11-dir', args.b11_dir, '--b18-dir', args.b18_dir, '--clip-cache', args.clip_cache, '--output', neural)),
        ('verify-neural', command('verify_results.py', '--neural', neural)),
        ('test-system-replay', command('evaluate_system_test.py', '--predictions', neural, '--output', system)),
        ('verify-neural-and-system', command('verify_results.py', '--neural', neural, '--system', system)),
        ('export-figures', command('plot_results.py', '--neural', neural, '--system', system, '--output', figures)),
    ]
    events = []
    for label, cmd in steps:
        start = datetime.now(timezone.utc).isoformat()
        write_json(audit / 'status.json', {'status': 'running', 'stage': label, 'start_utc': start, 'completed_stages': events})
        print('START', label, start, flush=True)
        with (audit / (label + '.log')).open('w') as stream:
            result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=os.environ.copy())
        event = {'stage': label, 'command': cmd, 'start_utc': start,
                 'end_utc': datetime.now(timezone.utc).isoformat(), 'exit_code': result.returncode}
        events.append(event)
        write_json(audit / 'commands.json', events)
        print('EXIT', label, result.returncode, event['end_utc'], flush=True)
        if result.returncode:
            write_json(audit / 'status.json', {'status': 'failed', 'stage': label, 'completed_stages': events})
            print((audit / (label + '.log')).read_text()[-5000:], flush=True)
            raise SystemExit(result.returncode)
    for path, expected in protected.items():
        if sha256(path) != expected:
            raise ValueError('A protected weight changed during evaluation: ' + path)
    write_json(audit / 'protected_weights.json', {'status': 'unchanged', 'sha256_before_and_after': protected})
    verification = json.loads((audit / 'verify-neural-and-system.log').read_text())
    write_json(audit / 'independent_verification.json', verification)
    write_json(audit / 'status.json', {'status': 'completed', 'end_utc': datetime.now(timezone.utc).isoformat(),
               'completed_stages': events, 'model_training': False, 'test_checkpoint_selection': False})
    print('All held-out evaluation and verification stages completed', flush=True)


if __name__ == '__main__':
    main()
