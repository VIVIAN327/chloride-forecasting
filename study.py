"""Copy a verified source allowlist to fresh scratch space or test it on generated data."""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def manifest():
    paths = []
    for line in (ROOT/'MANIFEST.txt').read_text(encoding='utf8').splitlines():
        digest, name = line.split('  ', 1)
        path = ROOT / name
        if (not path.resolve().is_relative_to(ROOT) or path.is_symlink() or
            fingerprint(path)!=digest or name in paths):
            raise SystemExit('Missing, altered or unsafe entry: '+name)
        if name.endswith('.py'):
            compile(path.read_bytes(), name, 'exec')
        paths.append(name)
    return paths

def stage(dst):
    dst = dst.resolve()
    if dst.is_relative_to(ROOT) or dst.exists():
        raise SystemExit('Choose a NEW directory outside this source tree.')
    files = manifest()
    dst.mkdir(parents=True)
    for name in files + ['MANIFEST.txt']:
        path = dst / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, path)
    # A scratch directory must never be treated as a source release.
    (dst/'.gitignore').write_text('*\n',encoding='utf8')
    (dst/'.gitattributes').write_text('* text eol=lf\n',encoding='utf8')
    (dst/'PRIVATE_RUN').write_text('Keep the entire directory private.\n',encoding='utf8')
    print('Verified and staged',len(files),'listed files. Keep the scratch tree private.')

def smoke(dst, tf=None, models=False, external=None):
    if dst.exists() or dst.resolve().is_relative_to(ROOT):
        raise SystemExit('Use a fresh smoke directory outside the repository.')
    manifest()
    dst.mkdir(parents=True)
    runner = dst/'source'
    stage(runner)
    py = sys.executable
    self_env = dict(os.environ, PYTHONHASHSEED='42', PYTHONDONTWRITEBYTECODE='1',
                    PYTHONPATH='', CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2',
                    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                    TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')
    def run(exe,*args):
        subprocess.run([str(exe),'-B','-X','utf8',*map(str,args)],cwd=runner,
                       env=self_env,check=True)
    run(py,'check_methods.py')
    run(py,'demo.py','--out',dst/'baseline')
    if tf:
        run(tf,'demo.py','--out',dst/'cnn','--cnn')
    if models or external:
        run(py,'check_adapters.py',*(['--external','--external-root',external] if external else []))
    if models or tf or external:
        args=[dst/'jobs']
        if tf: args.extend(['--tf',tf])
        if models: args.append('--tree')
        if external: args.extend(['--external-root',external])
        run(py,'smoke_models.py',*args)
    print('PASS synthetic checks. No empirical replication or real inputs.')

def main():
    if not __debug__: raise SystemExit('Assertions must be enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='op',required=True)
    sub.add_parser('verify')
    sub.add_parser('stage').add_argument('directory',type=Path)
    test=sub.add_parser('smoke')
    test.add_argument('directory',type=Path)
    test.add_argument('--tf',type=Path,help='Absolute path to the TensorFlow interpreter')
    test.add_argument('--tree',action='store_true',help='Run the twelve XGBoost heads')
    test.add_argument('--external-root',type=Path,help='Locally prepared reference directory containing the authorized vendor modules')
    a=parser.parse_args()
    if a.op=='verify':
        paths = manifest()
        expected = set(paths) | {'MANIFEST.txt', '.gitattributes', '.gitignore'}
        actual = set()
        for base, dirs, names in os.walk(ROOT):
            if Path(base)==ROOT and '.git' in dirs:
                dirs.remove('.git')
            for name in dirs + names:
                p = Path(base)/name
                if p.is_symlink() or getattr(p, 'is_junction', lambda: False)():
                    raise SystemExit('Unexpected linked path in source directory.')
            actual.update((Path(base)/name).relative_to(ROOT).as_posix() for name in names)
        if actual!=expected:
            raise SystemExit('Unlisted or missing files. Check the source directory before sharing.')
        print('PASS',len(paths),'manifest entries, syntax and file list.')
    elif a.op=='stage':stage(a.directory)
    elif a.op=='smoke':smoke(a.directory.resolve(),a.tf.resolve() if a.tf else None,a.tree,a.external_root.resolve() if a.external_root else None)
if __name__=='__main__':main()
