import contextlib
import io
import os
import sys
import unittest
from unittest import mock

from fxbex import devices, portal
from fxbex.cli import main
from fxbex.devices import Npu

BOTH_FREE = [Npu(1, False, '-'), Npu(3, False, '-')]


def npu_seen_by(argv, target, rows=BOTH_FREE, env=None):
    seen = []
    def stop(*args, **kwargs):
        seen.append(os.environ.get(devices.ENV))
        raise ValueError('stop here')
    with mock.patch.dict(os.environ, env or {}), mock.patch(target, stop), \
         mock.patch.object(devices, 'npus', lambda: rows), \
         mock.patch('fxbex.settings.runtime_python', lambda: sys.executable), \
         contextlib.redirect_stderr(io.StringIO()) as err:
        if not env:
            os.environ.pop(devices.ENV, None)
        main(argv)
    return seen, err.getvalue()


class DeviceOption(unittest.TestCase):
    def test_run_and_serve_pass_the_chip_on(self):
        self.assertEqual(npu_seen_by(['run', 'm', '--sample', '--device', '3'], 'fxbex.hub.resolve_package')[0], ['3'])
        self.assertEqual(npu_seen_by(['serve', 'm', '--device', 'NPU-3'], 'fxbex.portal.launch')[0], ['3'])
        self.assertEqual(npu_seen_by(['serve', 'm', '--device', 'npu:1'], 'fxbex.portal.launch')[0], ['1'])

    def test_no_option_leaves_the_default(self):
        self.assertEqual(npu_seen_by(['serve', 'm'], 'fxbex.portal.launch')[0], [None])

    def test_busy_npu_is_refused_with_the_free_ones(self):
        rows = [Npu(1, True, '5.00%'), Npu(3, False, '-')]
        seen, err = npu_seen_by(['serve', 'm', '--device', '1'], 'fxbex.portal.launch', rows)
        self.assertEqual(seen, [])
        self.assertIn('--device 3', err)

    def test_chip_from_the_environment_counts_as_a_request(self):
        self.assertEqual(npu_seen_by(['serve', 'm'], 'fxbex.portal.launch', env={devices.ENV: '3'})[0], ['3'])

    def test_bad_device_is_rejected(self):
        for bad in ('0,1', 'npu', '-1', 'x'):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(['run', 'm', '--device', bad])

    def test_console_serve_command_keeps_the_device(self):
        manager = portal.ModelManager([{'id': 'a/b'}])
        with mock.patch.dict(os.environ, {devices.ENV: '3'}):
            self.assertIn('--device 3', manager.commands('a/b', [], None, 8000)['serve'])
        manager.close()
