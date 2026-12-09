import contextlib
import io
import os
import sys
import unittest
from unittest import mock

from fxbex import portal
from fxbex.cli import main


def chips_seen_by(argv, target):
    seen = []
    def stop(*args, **kwargs):
        seen.append(os.environ.get('FURIOSA_VISIBLE_CHIPS'))
        raise ValueError('stop here')
    with mock.patch.dict(os.environ), mock.patch(target, stop), \
         mock.patch('fxbex.settings.runtime_python', lambda: sys.executable), \
         contextlib.redirect_stderr(io.StringIO()):
        os.environ.pop('FURIOSA_VISIBLE_CHIPS', None)
        main(argv)
    return seen


class DeviceOption(unittest.TestCase):
    def test_run_and_serve_limit_the_visible_chip(self):
        self.assertEqual(chips_seen_by(['run', 'm', '--sample', '--device', '1'], 'fxbex.hub.resolve_package'), ['1'])
        self.assertEqual(chips_seen_by(['serve', 'm', '--device', 'npu:3'], 'fxbex.portal.launch'), ['3'])
        self.assertEqual(chips_seen_by(['serve', 'm'], 'fxbex.portal.launch'), [None])

    def test_bad_device_is_rejected(self):
        for bad in ('0,1', 'npu', '-1', 'furiosa:x'):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(['run', 'm', '--device', bad])

    def test_console_serve_command_keeps_the_device(self):
        manager = portal.ModelManager([{'id': 'a/b'}])
        with mock.patch.dict(os.environ, FURIOSA_VISIBLE_CHIPS='1'):
            self.assertIn('--device 1', manager.commands('a/b', [], None, 8000)['serve'])
        manager.close()
