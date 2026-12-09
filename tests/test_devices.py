import io
import os
import unittest
from unittest import mock

from fxbex import devices
from fxbex.devices import Npu, choose, device_name, parse_status

STATUS = """\
+------+--------+---------------------------+-------------+
| Arch | Device | Memory                    | Utilization |
+------+--------+---------------------------+-------------+
| RNGD | npu1   | 12.00/47.50 GiB  (25.26%) |    37.50%   |
+------+--------+---------------------------+-------------+
| RNGD | npu3   |  0.00/47.50 GiB   (0.00%) |      -      |
+------+--------+---------------------------+-------------+
"""
FREE_BOTH = [Npu(1, False, '-'), Npu(3, False, '-')]
ONE_BUSY = [Npu(1, True, '37.50%'), Npu(3, False, '-')]
ALL_BUSY = [Npu(1, True, '1.00%'), Npu(3, True, '2.00%')]


def setUpModule():
    global _lang
    _lang = mock.patch.dict(os.environ, {'FXBX_LANG': 'en'})
    _lang.start()


def tearDownModule():
    _lang.stop()


class Status(unittest.TestCase):
    def test_dash_means_free_and_a_number_means_busy(self):
        self.assertEqual(parse_status(STATUS), ONE_BUSY)

    def test_garbage_is_no_npus(self):
        self.assertEqual(parse_status('furiosa-smi: command failed'), [])

    def test_logical_device_follows_the_chip_rank(self):
        with mock.patch.dict(os.environ, {devices.ENV: '3'}), mock.patch.object(devices, 'npus', lambda: FREE_BOTH):
            self.assertEqual(device_name(), 'furiosa:1')
        with mock.patch.dict(os.environ, {devices.ENV: '1'}), mock.patch.object(devices, 'npus', lambda: FREE_BOTH):
            self.assertEqual(device_name(), 'furiosa:0')
        with mock.patch.dict(os.environ), mock.patch.object(devices, 'npus', lambda: FREE_BOTH):
            os.environ.pop(devices.ENV, None)
            self.assertEqual(device_name(), 'furiosa:0')

    def test_unknown_chip_is_an_error(self):
        with mock.patch.dict(os.environ, {devices.ENV: '9'}), mock.patch.object(devices, 'npus', lambda: FREE_BOTH):
            with self.assertRaisesRegex(ValueError, 'NPU-9'):
                device_name()


class Choose(unittest.TestCase):
    def run_choose(self, requested, rows, keys=(), interactive=False):
        out = io.StringIO()
        return choose(requested, rows, interactive=interactive, keys=iter(keys), out=out), out.getvalue()

    def test_free_request_is_accepted(self):
        self.assertEqual(self.run_choose(3, ONE_BUSY)[0], 3)

    def test_busy_request_names_the_free_ones(self):
        with self.assertRaises(ValueError) as caught:
            self.run_choose(1, ONE_BUSY)
        self.assertIn('NPU-1', str(caught.exception))
        self.assertIn('--device 3', str(caught.exception))

    def test_missing_request_lists_what_exists(self):
        with self.assertRaisesRegex(ValueError, 'NPU-1.*NPU-3'):
            self.run_choose(7, FREE_BOTH)

    def test_everything_busy_says_so(self):
        with self.assertRaisesRegex(ValueError, 'All NPUs are busy'):
            self.run_choose(None, ALL_BUSY)

    def test_no_choice_keeps_the_default_when_it_is_free(self):
        self.assertIsNone(self.run_choose(None, FREE_BOTH)[0])

    def test_non_interactive_with_a_busy_default_asks_for_device(self):
        with self.assertRaisesRegex(ValueError, '--device 3'):
            self.run_choose(None, ONE_BUSY)

    def test_single_free_npu_is_picked_without_asking(self):
        chosen, text = self.run_choose(None, ONE_BUSY, interactive=True)
        self.assertEqual(chosen, 3)
        self.assertIn('NPU-3', text)

    def test_arrow_keys_and_enter(self):
        chosen, text = self.run_choose(None, FREE_BOTH, ['down', 'enter'], interactive=True)
        self.assertEqual(chosen, 3)
        self.assertIn('1. NPU-1', text)

    def test_number_key_selects_immediately(self):
        self.assertEqual(self.run_choose(None, FREE_BOTH, ['3'], interactive=True)[0], 3)

    def test_busy_npu_cannot_be_picked_by_number_or_arrow(self):
        rows = [Npu(1, False, '-'), Npu(2, True, '9.00%'), Npu(3, False, '-')]
        chosen, text = self.run_choose(None, rows, ['2', 'down', 'enter'], interactive=True)
        self.assertEqual(chosen, 3)  # down skips the busy NPU-2
        self.assertIn('in use', text)

    def test_quit_cancels(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_choose(None, FREE_BOTH, ['q'], interactive=True)


if __name__ == '__main__':
    unittest.main()


class LockPerChip(unittest.TestCase):
    def lock_for(self, chip):
        from fxbex.settings import lock_path
        env = {'FXBEX_NPU_LOCK': '/tmp/fxbx-test/npu.lock'}
        if chip is not None:
            env[devices.ENV] = str(chip)
        with mock.patch.dict(os.environ, env), mock.patch.object(devices, 'npus', lambda: FREE_BOTH):
            if chip is None:
                os.environ.pop(devices.ENV, None)
            return lock_path().name

    def test_first_chip_keeps_the_shared_lock_name_and_others_get_their_own(self):
        self.assertEqual(self.lock_for(None), 'npu.lock')
        self.assertEqual(self.lock_for(1), 'npu.lock')
        self.assertEqual(self.lock_for(3), 'npu.lock.npu3')


class BusyHint(unittest.TestCase):
    def test_lock_conflict_points_at_the_other_free_chip(self):
        with mock.patch.dict(os.environ, {devices.ENV: '1'}), mock.patch.object(devices, 'npus', lambda: FREE_BOTH):
            self.assertIn('--device 3', devices.busy_hint())
        with mock.patch.dict(os.environ, {devices.ENV: '1'}), mock.patch.object(devices, 'npus', lambda: [Npu(1, False, '-')]):
            self.assertEqual(devices.busy_hint(), '')


class Language(unittest.TestCase):
    def say(self, env):
        with mock.patch.dict(os.environ, env, clear=False):
            for name in ('FXBX_LANG', 'LC_ALL', 'LC_MESSAGES', 'LANG'):
                if name not in env:
                    os.environ.pop(name, None)
            try:
                choose(7, FREE_BOTH, interactive=False)
            except ValueError as error:
                return str(error)

    def test_english_is_the_default(self):
        self.assertIn('no such NPU', self.say({}))
        self.assertIn('no such NPU', self.say({'LANG': 'fr_FR.UTF-8'}))

    def test_korean_follows_the_locale_or_fxbx_lang(self):
        self.assertIn('없는 NPU', self.say({'LANG': 'ko_KR.UTF-8'}))
        self.assertIn('없는 NPU', self.say({'FXBX_LANG': 'ko'}))
        self.assertIn('no such NPU', self.say({'FXBX_LANG': 'en', 'LANG': 'ko_KR.UTF-8'}))
