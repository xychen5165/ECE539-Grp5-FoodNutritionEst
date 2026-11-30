"""Restore B11/B12 review sources and small evidence outside the checkout."""
import argparse,hashlib,importlib.util,json,shutil,subprocess
from pathlib import Path
PACKAGE_ROOT=Path(__file__).resolve().parents[3]

def restore(destination,repo_root=None,initialize_git=False):
    repo=Path(repo_root or PACKAGE_ROOT).resolve();dest=Path(destination).resolve()
    old=repo/'experiments/008-b-two-block-clip/code/prepare_workspace.py'
    spec=importlib.util.spec_from_file_location('previous_record_preparer',old);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    provenance=module.restore(dest,repo_root=repo,initialize_git=False)
    manifest=json.loads(Path(__file__).with_name('workspace-manifest.json').read_text());copied=0
    for target,row in manifest['source_files'].items():
        rel=Path(target);assert not rel.is_absolute() and '..' not in rel.parts
        src=repo/row['package_path'];assert hashlib.sha256(src.read_bytes()).hexdigest()==row['sha256']
        out=dest/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,out);copied+=1
    for condition,dirname in manifest['cases'].items():
        src=repo/'experiments'/dirname;out=dest/'artifacts/record-review'/condition;out.mkdir(parents=True)
        for filename in ['environment.json','comparison.json','protocol.json']:
            shutil.copy2(src/filename,out/filename)
        shutil.copytree(src/'results',out/'results')
        for filename in ['feature-manifest.json']:
            if (src/filename).exists():shutil.copy2(src/filename,out/filename)
        target=dest/'experiments'/dirname/'protocol.json';target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src/'protocol.json',target)
    diagnostic=repo/'experiments/015-b-dev-error-analysis'
    shutil.copytree(diagnostic/'results',dest/'artifacts/record-review/diagnostics')
    shutil.copytree(diagnostic/'manifests',dest/'artifacts/record-review/diagnostic-manifests')
    assert not (dest/'data/splits/test.csv').exists()
    provenance.update(B11_B12_sources_copied=copied,B11_B12_review_evidence_restored=True,
        source_overlay_note='New workspace is for B11/B12 checks. The original 008 helper still restores the earlier exact B6-B10 source set separately.',
        git_initialized=False,training_started=False,network_accessed=False,final_test_copied=False)
    provenance['git_initialized']=initialize_git
    (dest/'workspace-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    if initialize_git:
        subprocess.run(['git','init','-b','experiment/reproduction'],cwd=dest,check=True,stdout=subprocess.DEVNULL)
        subprocess.run(['git','add','.'],cwd=dest,check=True)
        subprocess.run(['git','-c','user.name=Experiment reproduction','-c','user.email=reproduction@example.invalid','commit','-m','Freeze restored experiment workspace'],cwd=dest,check=True,stdout=subprocess.DEVNULL)
        assert not subprocess.check_output(['git','remote'],cwd=dest,text=True).strip()
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=dest,text=True).strip()
    return provenance

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',type=Path,required=True);p.add_argument('--repo-root',type=Path);p.add_argument('--initialize-git',action='store_true',help='Optional private snapshot for an explicitly requested rerun, never a remote');a=p.parse_args();print(json.dumps(restore(a.destination,a.repo_root,a.initialize_git),indent=2))
