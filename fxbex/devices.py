"""Choose which RNGD chip fxbX uses.

The SDK has no chip-selection variable: it lists every /dev/rngd/npu*mgmt as a logical device
furiosa:0, furiosa:1, ... Under the fusion8/single policy every package is qualified for, logical
device N is the N-th chip by number. So the chosen chip travels as FXBX_NPU and becomes an index here.
"""
from collections import namedtuple
import os
import re
import shutil
import subprocess
import sys

from .i18n import t

ENV = 'FXBX_NPU'
Npu = namedtuple('Npu', 'id busy load')
_index = {}


def parse_status(text):
    """`furiosa-smi status` rows; a '-' utilization means idle, anything else means in use."""
    rows = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        match = len(cells) >= 4 and re.fullmatch(r'npu(\d+)', cells[1])
        if match:
            rows.append(Npu(int(match[1]), cells[-1] != '-', cells[-1]))
    return sorted(rows)


def npus():
    """Every visible chip, or [] when furiosa-smi is missing or fails (a laptop, a container)."""
    if not shutil.which('furiosa-smi'):
        return []
    try:
        done = subprocess.run(['furiosa-smi', 'status'], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_status(done.stdout) if done.returncode == 0 else []


def device_name():
    """The torch device for the chosen chip; furiosa:0 when none was chosen."""
    chip = os.environ.get(ENV)
    if chip is None:
        return 'furiosa:0'
    if chip not in _index:
        ids = [row.id for row in npus()]
        if int(chip) not in ids:
            raise ValueError(t('NPU-{chip} not found. Visible NPUs: {ids}', chip=chip, ids=', '.join(f'NPU-{i}' for i in ids) or t('(none)')))
        _index[chip] = ids.index(int(chip))
    return f'furiosa:{_index[chip]}'


def is_first_chip():
    chip = os.environ.get(ENV)
    rows = npus() if chip else []
    return not rows or rows[0].id == int(chip)


def busy_hint():
    """Where else to run when another fxbX job holds this chip's lock."""
    rows = npus()
    mine = int(os.environ[ENV]) if ENV in os.environ else rows[0].id if rows else None
    other = [r for r in rows if not r.busy and r.id != mine]
    return ' ' + t('To run on another NPU, add {options}.', options=', '.join(f'--device {r.id}' for r in other)) if other else ''


def check_bundled(root):
    """Bundled adapters spell furiosa:0 themselves; they cannot follow a chip choice."""
    name = device_name()
    if name == 'furiosa:0':
        return
    for source in sorted((root / 'python').rglob('*.py')):
        if 'furiosa:0' in source.read_text(errors='replace'):
            raise ValueError(t('This package hard-codes the first chip (furiosa:0), so NPU-{chip} cannot be used. '
                               'Run without --device, or use a republished package.', chip=os.environ[ENV]))


def _label(row):
    return f'NPU-{row.id}'


def _free_hint(rows):
    free = [r for r in rows if not r.busy]
    if not free:
        return t('All NPUs are busy right now. Try again when a job finishes (fxbx doctor shows the status).')
    return t('Available NPUs: {items}', items=', '.join(f'{_label(r)} (--device {r.id})' for r in free))


def _render(rows, at, note, out):
    lines = [t('Choose an NPU  (↑↓ move · number key picks directly · Enter confirm · q cancel)')]
    for i, row in enumerate(rows):
        text = f'{row.id}. {_label(row)}  ' + (t('in use ({load})', load=row.load) if row.busy else t('available'))
        if row.busy:
            text = f'\x1b[90m  {text}\x1b[0m' if out.isatty() else f'  {text}'
        else:
            text = ('\x1b[1m> ' + text + '\x1b[0m') if i == at and out.isatty() else ('> ' if i == at else '  ') + text
        lines.append(text)
    lines.append(note)
    return lines


def _pick(rows, keys, out):
    at = next(i for i, r in enumerate(rows) if not r.busy)
    note, drawn = '', 0
    while True:
        lines = _render(rows, at, note, out)
        if drawn and out.isatty():
            out.write(f'\x1b[{drawn}A\r')
        out.write(''.join(line + ('\x1b[K\n' if out.isatty() else '\n') for line in lines))
        out.flush()
        drawn, note = len(lines), ''
        key = next(keys, 'q')
        if key in ('up', 'down', 'k', 'j'):
            step = -1 if key in ('up', 'k') else 1
            free = [i for i, r in enumerate(rows) if not r.busy and (i - at) * step > 0]
            at = (min if step > 0 else max)(free) if free else at
        elif key == 'enter':
            return rows[at].id
        elif key.isdigit():
            row = next((r for r in rows if r.id == int(key)), None)
            if row is None:
                note = t('NPU-{key}: no such NPU.', key=key)
            elif row.busy:
                note = t('{label}: in use, cannot be selected.', label=_label(row))
            else:
                return row.id
        elif key in ('q', 'esc'):
            raise KeyboardInterrupt


def read_keys(fd=0):
    """Keys from a terminal: 'up', 'down', 'enter', 'esc', or a typed character."""
    import select
    import termios
    import tty
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while (ch := os.read(fd, 1)):
            if ch == b'\x1b':
                rest = os.read(fd, 2) if select.select([fd], [], [], 0.05)[0] else b''
                yield {b'[A': 'up', b'[B': 'down'}.get(rest, 'esc')
            elif ch in (b'\r', b'\n'):
                yield 'enter'
            elif ch == b'\x03':
                raise KeyboardInterrupt
            else:
                yield ch.decode('ascii', 'ignore')
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def can_ask():
    try:
        import termios  # noqa: F401  # shortcut: no picker on Windows, --device still works
    except ImportError:
        return False
    return sys.stdin.isatty() and sys.stderr.isatty()


def choose(requested, rows, *, interactive, keys=None, out=sys.stderr):
    """The chip number to use, or None to keep the SDK default (the first chip).

    A requested chip must exist and be idle. With no request, ask on a terminal;
    off a terminal, only say what is free when the default chip is taken.
    """
    if not rows:
        return None if requested is None else _fail(t('Could not read the NPU list, so NPU-{n} cannot be checked. Run furiosa-smi status.', n=requested))
    if requested is not None:
        row = next((r for r in rows if r.id == requested), None)
        if row is None:
            _fail(t('NPU-{n}: no such NPU. Visible NPUs: {ids}', n=requested, ids=', '.join(_label(r) for r in rows)))
        if row.busy:
            _fail(t('NPU-{n}: in use (utilization {load}). {hint}', n=requested, load=row.load, hint=_free_hint(rows)))
        return requested
    free = [r for r in rows if not r.busy]
    if not free:
        _fail(_free_hint(rows))
    if interactive and len(rows) > 1:
        if len(free) == 1:
            out.write(t('Only {label} is idle, so it is used.', label=_label(free[0])) + '\n')
            return free[0].id
        keys = keys if keys is not None else read_keys()
        try:
            chosen = _pick(rows, keys, out)
        finally:
            getattr(keys, 'close', lambda: None)()
        out.write(t('Selected: {label}. Next time, pass --device {n} to skip this prompt.',
                    label=_label(next(r for r in rows if r.id == chosen)), n=chosen) + '\n')
        return chosen
    if rows[0].busy:
        _fail(t('The default NPU ({label}) is in use. {hint}', label=_label(rows[0]), hint=_free_hint(rows)))
    return None


def _fail(message):
    raise ValueError(message)
