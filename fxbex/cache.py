"""`fxbx cache list|remove|clear`: what each downloaded model holds on disk, and removing one model.

A model is the version folder fxbX keeps (`<cache>/models/<org>/<name>/<version>/`: the package and
its sidecars), the package file Hugging Face downloaded it from (the same file since 0.10.12, a
hard link), and the original checkpoint files a package names (downloaded on first run into the
Hugging Face cache). Sizes count each file on disk once.
"""
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

from .hub import PACKAGE_SUFFIXES

SOURCE_SUFFIX = '.source.json'   # written beside a downloaded package: where in the HF cache it came from


def hf_hub_cache():
    try:
        from huggingface_hub import constants
        return Path(constants.HF_HUB_CACHE)
    except ImportError:
        if os.environ.get('HF_HUB_CACHE'):
            return Path(os.environ['HF_HUB_CACHE'])
        home = os.environ.get('HF_HOME') or Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'huggingface'
        return Path(home)/'hub'


def _snapshot(hub, repo, revision, name):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo or '') or not re.fullmatch('[0-9a-f]{40}', revision or ''):
        return None
    if '..' in Path(name).parts or name.startswith('/'):
        return None
    return hub/('models--'+repo.replace('/', '--'))/'snapshots'/revision/name


def _originals(package):
    """[(repo, revision, file)] of the original checkpoint the package names, if any."""
    refs = []
    try:
        with zipfile.ZipFile(package) as archive:
            names = set(archive.namelist())
            sources = []
            if 'original_checkpoint.json' in names:
                sources.append(json.loads(archive.read('original_checkpoint.json')))
            if 'execution_plan.json' in names:
                plan = json.loads(archive.read('execution_plan.json'))
                sources.append(((plan.get('source_metadata') or {}).get('checkpoint')) or {})
    except (OSError, zipfile.BadZipFile, ValueError, KeyError):
        return refs
    for source in sources:
        if isinstance(source, dict) and isinstance(source.get('files'), dict):
            refs += [(source.get('repo', ''), source.get('revision', ''), name) for name in source['files']]
    return refs


def _catalog_release(model, version, state={}):
    """(repo, revision, file) of model@version from the catalog; None when offline or unknown."""
    if 'catalog' not in state:
        try:
            from urllib.request import urlopen
            from .hub import CATALOG
            with urlopen(CATALOG, timeout=10) as response:
                state['catalog'] = json.loads(response.read(4_000_001))
        except (OSError, ValueError):
            state['catalog'] = None
    for entry in (state['catalog'] or {}).get('models', []):
        if entry['model'].get('source_repo') == model and entry['release'].get('version') == version:
            parts = entry['release']['artifact_url'].split('huggingface.co/', 1)[-1].split('/')
            if len(parts) >= 5 and parts[2] == 'resolve':
                return '/'.join(parts[:2]), parts[3], '/'.join(parts[4:])
    return None


def _hf_package(package, hub, model, version):
    """The HF cache snapshot entry the package was downloaded from.

    Recorded beside the package since 0.10.13; else the snapshot entry that is the same file
    (hard link, 0.10.12); else the release the catalog names (older copies).
    """
    try:
        source = json.loads(package.with_name(package.name+SOURCE_SUFFIX).read_text())
        return _snapshot(hub, source['repo'], source['revision'], source['file'])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        st = package.stat()
        if st.st_nlink > 1:
            for entry in hub.glob('models--*/snapshots/*/**/*'):
                if entry.is_symlink() and os.path.samestat(entry.stat(), st):
                    return entry
    except OSError:
        pass
    release = _catalog_release(model, version)
    return _snapshot(hub, *release) if release else None


def _files(path):
    if path.is_symlink() or path.is_file():
        return [path]
    return [p for p in path.rglob('*') if p.is_file() and not p.is_symlink()] if path.is_dir() else []


def _disk(paths, seen):
    total = 0
    for path in paths:
        try:
            st = path.stat()
        except OSError:
            continue
        key = (st.st_dev, st.st_ino)
        if key not in seen:
            seen.add(key)
            total += st.st_size
    return total


def scan(root=None, hub=None):
    """One row per downloaded model version, sizes counted once across all rows."""
    from .settings import cache_root
    root = Path(root or cache_root()/'models')
    hub = Path(hub or hf_hub_cache())
    rows, seen = [], set()
    folders = sorted({p.parent for suffix in PACKAGE_SUFFIXES for p in root.rglob('*'+suffix)}) if root.exists() else []
    for folder in folders:
        packages = sorted(p for suffix in PACKAGE_SUFFIXES for p in folder.glob('*'+suffix))
        rel = folder.relative_to(root).parts
        model, version = ('/'.join(rel[:-1]), rel[-1]) if len(rel) >= 2 else (rel[0], '-')
        own = _files(folder)
        hf_pkg = [p for p in (_hf_package(pkg, hub, model, version) for pkg in packages) if p is not None and p.exists()]
        originals = []
        for pkg in packages:
            for repo, revision, name in _originals(pkg):
                path = _snapshot(hub, repo, revision, name)
                if path is not None and path.exists():
                    originals.append((repo, revision, name, path))
        package_bytes = _disk(own+hf_pkg, seen)
        original_bytes = _disk([o[3] for o in originals], seen)
        rows.append(dict(model=model, version=version, folder=str(folder), packages=[str(p) for p in packages],
                         hf_package=[str(p) for p in hf_pkg], originals=[dict(repo=r, revision=v, file=n, path=str(p))
                                                                       for r, v, n, p in originals],
                         package_bytes=package_bytes, original_bytes=original_bytes))
    return root, hub, rows


def human(n):
    for unit in ('B', 'K', 'M', 'G', 'T'):
        if n < 1024 or unit == 'T':
            return f'{n:.0f}{unit}' if unit == 'B' else f'{n:.1f}{unit}'
        n /= 1024


def table(root, hub, rows):
    lines = [f'fxbX cache: {root}', f'HF cache:   {hub}', '']
    if not rows:
        return '\n'.join(lines+['No downloaded models.'])
    head = ('MODEL', 'VERSION', 'PACKAGE', 'ORIGINAL', 'TOTAL')
    body = [(r['model'], r['version'], human(r['package_bytes']), human(r['original_bytes']) if r['originals'] else '-',
             human(r['package_bytes']+r['original_bytes'])) for r in rows]
    total = sum(r['package_bytes']+r['original_bytes'] for r in rows)
    foot = ('Total on disk', '', '', '', human(total))
    width = [max(len(row[i]) for row in [head, *body, foot]) for i in range(5)]
    fmt = lambda row: '  '.join(cell.ljust(width[i]) if i < 2 else cell.rjust(width[i]) for i, cell in enumerate(row)).rstrip()
    lines += [fmt(head), *map(fmt, body), '', fmt(foot), '',
              'PACKAGE: the package and its sidecars (shared with the HF cache when linked). '
              'ORIGINAL: original checkpoint files the package downloads on first run.',
              'Remove one model: fxbx cache remove MODEL[@VERSION]']
    return '\n'.join(lines)


def _matches(row, query):
    name, _, version = query.partition('@')
    model = row['model']
    named = name in (model, model.split('/')[-1])
    return named and (not version or row['version'] == version)


def _drop_snapshot(path, hub):
    """Remove one HF snapshot entry and its blob when no other snapshot entry of that repo points to it."""
    path = Path(path)
    blob = path.resolve()
    repo = next((p for p in path.parents if p.parent == hub), None)
    path.unlink(missing_ok=True)
    if repo is None or not blob.exists() or blob == path:
        return
    still = any(p.is_symlink() and p.resolve() == blob for p in (repo/'snapshots').rglob('*'))
    if not still:
        blob.unlink(missing_ok=True)


def confirm(question, yes=False, out=None):
    """--yes, else a y/N question on a terminal; without a terminal nothing is deleted."""
    out = out or sys.stdout
    if yes:
        return True
    if not sys.stdin.isatty():
        print('Nothing was deleted: no terminal to confirm on. Add --yes to delete.', file=out)
        return False
    try:
        answer = input(question+' [y/N] ')
    except EOFError:
        answer = ''
    if answer.strip().lower() in ('y', 'yes'):
        return True
    print('Nothing was deleted.', file=out)
    return False


def remove(query, *, yes=False, keep_originals=False, root=None, hub=None, out=None):
    out = out or sys.stdout
    root, hub, rows = scan(root, hub)
    chosen = [r for r in rows if _matches(r, query)]
    if not chosen:
        raise ValueError(f'No downloaded model matches {query}; see fxbx cache list')
    kept = [r for r in rows if r not in chosen]
    shared = {o['path'] for r in kept for o in r['originals']} | {p for r in kept for p in r['hf_package']}
    plan, total = [], 0
    for r in chosen:
        originals = [] if keep_originals else [o['path'] for o in r['originals'] if o['path'] not in shared]
        size = r['package_bytes'] + (0 if keep_originals else r['original_bytes'])
        total += size
        print(f"{r['model']}@{r['version']} ({human(size)})", file=out)
        print('  '+r['folder'], file=out)
        for p in r['hf_package']+originals:
            print('  HF cache: '+p, file=out)
        plan.append((r, originals))
    noun = f'{len(chosen)} models' if len(chosen) > 1 else 'this model'
    if not confirm(f'Remove {noun} ({human(total)})?', yes, out):
        return 1
    for r, originals in plan:
        if Path(r['folder']).is_symlink():
            raise ValueError('Refusing to remove a symlinked model folder')
        shutil.rmtree(r['folder'])
        for p in r['hf_package']+originals:
            _drop_snapshot(p, hub)
        parent = Path(r['folder']).parent
        while parent != root and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent
        print(f"Removed {r['model']}@{r['version']}", file=out)
    return 0
