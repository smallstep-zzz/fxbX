"""Verification receipts say where a package was verified. They never decide whether it may run.

A producer (FuryNo5) verifies a compiled package on one platform and records that platform in a receipt:
the artifact (FXB, execution plan, weights files) and the consumer (fxbX version and execution-relevant
source, SDK versions). A consumer given a receipt compares it with what it is running on and reports:

  verified            the same artifact on the same platform
  different_platform  the same artifact, but fxbX/SDK differ: it still runs, and the report says where
                      it was verified
  different_artifact  the receipt belongs to another build; it is ignored and says so
  unreadable          the receipt could not be read; it is ignored and says so
  unqualified         no receipt was given; nothing is claimed and nothing is printed

A package that is not verified on a platform may still be tried there. If it then fails, the error carries
a note naming the platform on which it did work.
"""
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import warnings

SCHEMA = 'tclmachine.qualification-receipt.v1'
MAX_RECEIPT_BYTES = 1024 * 1024
SDK_PACKAGES = ('torch', 'furiosa-torch', 'furiosa-tcc')
# Sources that decide how a plan is executed; a change to one is a different consumer.
CONSUMER_SOURCES = ('execution_fxb.py', 'graph_fxb.py', 'native_fxb.py', 'checkpoint.py', 'memory.py', 'merged.py')


def _file_sha256(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def consumer_identity():
    from . import __version__
    here = Path(__file__).resolve().parent
    sources = {name: _file_sha256(here / name) for name in CONSUMER_SOURCES if (here / name).is_file()}
    return {'fxbx': __version__, 'source_sha256': canonical_sha256(sources)}


def sdk_identity():
    versions = {}
    for name in SDK_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def weights_identity(weights):
    """File hashes for checkpoint-backed weights; None when the values cannot be tied to files."""
    from .checkpoint import SafeTensorWeights
    if not weights:
        return {}
    if not isinstance(weights, SafeTensorWeights):
        return None  # in-memory tensors have no file identity: the receipt cannot be matched to them
    files = sorted({Path(p) for p in weights._files.values()})
    root = Path(weights._files[next(iter(weights._files))]).parent
    return {'files': {str(p.relative_to(root)) if p.is_relative_to(root) else p.name: _file_sha256(p) for p in files}}


def qualification_bindings(fxb, plan, weights=None):
    """What a receipt is about: the artifact, and the platform running it."""
    return {'artifact': {'fxb_sha256': _file_sha256(fxb), 'plan_sha256': canonical_sha256(plan),
                         'weights': weights_identity(weights)},
            'platform': {'consumer': consumer_identity(), 'sdk': sdk_identity()}}


def load_receipt(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_RECEIPT_BYTES:
        raise ValueError('Receipt must be a regular file of at most 1 MiB')
    record = json.loads(path.read_text())
    if not isinstance(record, dict) or record.get('schema') != SCHEMA or record.get('status') != 'verified':
        raise ValueError('Not a verified qualification receipt')
    if not isinstance(record.get('bindings'), dict):
        raise ValueError('Receipt has no bindings')
    return record


def _differences(recorded, current, prefix=''):
    found = []
    for key in sorted(set(recorded) | set(current)):
        a, b = recorded.get(key), current.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            found += _differences(a, b, f'{prefix}{key}.')
        elif a != b:
            found.append({'field': prefix + key, 'verified': a, 'running': b})
    return found


def describe_platform(platform):
    sdk = platform.get('sdk', {})
    return (f"fxbx {platform.get('consumer', {}).get('fxbx')}, " +
            ', '.join(f'{name} {sdk.get(name)}' for name in SDK_PACKAGES if name in sdk))


def assess(receipt, bindings):
    """Compare a receipt with the current bindings. Never raises for a mismatch and never forbids running."""
    recorded = receipt['bindings']
    artifact_diff = _differences(recorded.get('artifact', {}), bindings['artifact'])
    if artifact_diff:
        return {'status': 'different_artifact', 'differences': artifact_diff,
                'message': 'This verification receipt is for a different build of the package and is ignored: '
                           + ', '.join(d['field'] for d in artifact_diff)}
    platform_diff = _differences(recorded.get('platform', {}), bindings['platform'])
    scope = receipt.get('scope') or {}
    if not platform_diff:
        return {'status': 'verified', 'differences': [], 'scope': scope,
                'message': 'Verified on this platform: ' + describe_platform(bindings['platform'])}
    return {'status': 'different_platform', 'differences': platform_diff, 'scope': scope,
            'verified_on': recorded.get('platform'),
            'message': 'This package was verified on ' + describe_platform(recorded.get('platform', {}))
                       + f'; this platform is {describe_platform(bindings["platform"])}. Running anyway.'}


UNQUALIFIED = {'status': 'unqualified', 'differences': [], 'message': ''}


def assess_session(path, plan, weights, receipt_path):
    """Report for a session; a receipt that cannot be used is reported, never raised."""
    if receipt_path is None:
        return dict(UNQUALIFIED)
    try:
        receipt = load_receipt(receipt_path)
    except (OSError, ValueError) as error:
        return {'status': 'unreadable', 'differences': [],
                'message': f'The verification receipt could not be used and is ignored: {error}'}
    report = assess(receipt, qualification_bindings(path, plan, weights))
    report['producer'] = receipt.get('producer')
    return report


def announce(report):
    if report['status'] in ('different_platform', 'different_artifact', 'unreadable'):
        warnings.warn(report['message'], RuntimeWarning, stacklevel=3)


def scope_notice(report, entry, output_device):
    """A note, not a refusal, when a call goes beyond what the receipt covers."""
    scope = (report or {}).get('scope') or {}
    if (report or {}).get('status') not in ('verified', 'different_platform') or not scope:
        return None
    if entry not in scope.get('entries', [entry]) or output_device not in scope.get('output_devices', [output_device]):
        return (f'Verification covered entries {scope.get("entries")} with output on {scope.get("output_devices")}; '
                f'this call ({entry}, output {output_device}) was not verified.')
    return None


def annotate_failure(error, report):
    """Say, on the error itself, where this package is known to work."""
    if not report or report.get('status') != 'different_platform':
        return
    add_note(error, 'Not verified on this platform. ' + report['message'].replace(' Running anyway.', '')
             + ' If this error comes from the SDK/fxbX difference, run it on the verified platform.')


def add_note(error, text):
    """PEP 678 notes on any Python: 3.11+ prints them with the traceback; 3.10 keeps them on the error."""
    notes = list(getattr(error, '__notes__', []))
    error.__notes__ = notes + [text]
