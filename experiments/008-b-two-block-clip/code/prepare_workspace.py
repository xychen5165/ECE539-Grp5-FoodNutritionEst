"""Restore verbatim execution files into a new external workspace, without training."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

PACKAGE_ROOT=Path(__file__).resolve().parents[3]
MANIFEST=Path(__file__).with_name('workspace-manifest.json')


def checked_relative(name):
    p=Path(name)
    if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe relative path: '+name)
    return p


def restore(destination,repo_root=None,initialize_git=False):
    repo=Path(repo_root or PACKAGE_ROOT).resolve();dest=Path(destination).resolve()
    if dest.exists():raise ValueError('Use a fresh destination; existing workspaces are never overwritten')
    if dest==repo or repo in dest.parents or dest==PACKAGE_ROOT or PACKAGE_ROOT in dest.parents:
        raise ValueError('The reproduction workspace must be outside the source repository')
    spec=json.loads(MANIFEST.read_text());checks=[]

    def plan(src,target,digest=None):
        if not src.is_file():raise FileNotFoundError(src)
        actual=hashlib.sha256(src.read_bytes()).hexdigest()
        if digest is not None and actual!=digest:raise ValueError('Source fingerprint changed: '+str(src))
        checks.append((src,dest/checked_relative(target),actual))

    for name,digest in spec['common_files'].items():plan(repo/checked_relative(name),name,digest)
    for name,digest in spec['split_hashes'].items():plan(repo/f'data/splits/{name}.csv',f'data/splits/{name}.csv',digest)
    for name,digest in spec['baseline_files'].items():plan(repo/checked_relative(name),name,digest)
    for mapping in spec['source_files'].values():
        for name,entry in mapping.items():plan(PACKAGE_ROOT/checked_relative(entry['package_path']),name,entry['sha256'])
    for condition,case in spec['cases'].items():
        source=PACKAGE_ROOT/'experiments'/case['directory'];review='artifacts/record-review/'+condition
        plan(source/'protocol.json','experiments/'+case['directory']+'/protocol.json')
        for p in (source/'results'/condition).iterdir():
            if p.is_file():plan(p,review+'/results/'+condition+'/'+p.name)
        plan(source/case['environment'],review+'/environment.json')
        plan(source/case['comparison'],review+'/comparison.json')
        for p in (source/'checks').rglob('*'):
            if p.is_file():plan(p,review+'/'+str(p.relative_to(source/'checks')))
        if condition in ('B6','B7'):plan(source/'code/verify_report.py','review-tools/'+condition+'/verify_report.py')
    destinations=[str(item[1]) for item in checks]
    if len(destinations)!=len(set(destinations)):raise ValueError('Duplicate reproduction target')
    dest.mkdir(parents=True)
    for src,target,digest in checks:
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:raise ValueError('Copy integrity failed: '+str(target))
    if (dest/'data/splits/test.csv').exists():raise AssertionError('Final-test split must not be restored')
    (dest/'.gitignore').write_text('artifacts/\n__pycache__/\n*.pyc\n.venv/\n*.pt\n*.pth\n*.npz\n')
    provenance={'base_main_commit':spec['base_main_commit'],'source_fingerprints_checked':True,
                'files_copied':len(checks),'test_split_copied':False,'raw_inputs_or_weights_copied':False,
                'training_started':False,'network_accessed':False,'git_initialized':initialize_git,
                'note':'This restored workspace is distinct from the historical execution commits.'}
    (dest/'workspace-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    if initialize_git:
        subprocess.run(['git','init','-b','ab-supplementary-experiments'],cwd=dest,check=True,stdout=subprocess.DEVNULL)
        subprocess.run(['git','add','.'],cwd=dest,check=True)
        subprocess.run(['git','-c','user.name=Experiment reproduction','-c','user.email=reproduction@example.invalid',
                        'commit','-m','Freeze restored experiment workspace'],cwd=dest,check=True,stdout=subprocess.DEVNULL)
        assert not subprocess.check_output(['git','remote'],cwd=dest,text=True).strip()
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=dest,text=True).strip()
    return provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--repo-root',type=Path,help='Shared-file root, normally inferred from this repository')
    parser.add_argument('--initialize-git',action='store_true',help='Optional private snapshot for a later training rerun; no remotes')
    args=parser.parse_args();print(json.dumps(restore(args.destination,args.repo_root,args.initialize_git),indent=2))


if __name__=='__main__':main()
