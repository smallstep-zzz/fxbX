"""A verification receipt reports where a package was verified; it never prevents running elsewhere."""
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import warnings

from fxbex import qualification as q
from fxbex.execution_fxb import ExecutionFXB

PLAN = {'tensors': {'x': {'kind': 'user_input'}}, 'entries': {'forward': {}}}


class Receipts(TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.fxb = self.directory / 'model.fxb'
        self.fxb.write_bytes(b'compiled package')
        self.path = self.directory / 'qualification.json'

    def receipt(self, bindings, scope=None):
        record = {'schema': q.SCHEMA, 'status': 'verified', 'producer': {'name': 'TCLMachine'},
                  'bindings': bindings, 'scope': scope or {'entries': ['forward'], 'output_devices': ['cpu']}}
        self.path.write_text(json.dumps(record))
        return record

    def here(self):
        return q.qualification_bindings(self.fxb, PLAN)

    def test_same_artifact_on_the_same_platform_is_verified(self):
        self.receipt(self.here())
        report = q.assess_session(self.fxb, PLAN, None, self.path)
        self.assertEqual(report['status'], 'verified')

    def test_other_sdk_or_fxbx_still_runs_and_says_where_it_was_verified(self):
        recorded = self.here()
        recorded['platform']['sdk']['furiosa-torch'] = '2026.1.0'
        recorded['platform']['consumer']['fxbx'] = '0.9.0'
        self.receipt(recorded)
        report = q.assess_session(self.fxb, PLAN, None, self.path)
        self.assertEqual(report['status'], 'different_platform')
        self.assertEqual({d['field'] for d in report['differences']}, {'sdk.furiosa-torch', 'consumer.fxbx'})
        self.assertIn('verified on fxbx 0.9.0', report['message'])
        self.assertIn('Running anyway', report['message'])
        with self.assertWarns(RuntimeWarning):
            q.announce(report)

    def test_a_receipt_for_another_build_is_ignored_not_enforced(self):
        recorded = self.here()
        recorded['artifact']['fxb_sha256'] = '0' * 64
        self.receipt(recorded)
        report = q.assess_session(self.fxb, PLAN, None, self.path)
        self.assertEqual(report['status'], 'different_artifact')
        self.assertIn('ignored', report['message'])

    def test_missing_or_broken_receipts_never_raise_and_no_receipt_is_silent(self):
        self.assertEqual(q.assess_session(self.fxb, PLAN, None, None)['status'], 'unqualified')
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            q.announce(q.assess_session(self.fxb, PLAN, None, None))  # nothing to say: must not warn
        for text in ('{not json', json.dumps({'schema': 'other'})):
            self.path.write_text(text)
            self.assertEqual(q.assess_session(self.fxb, PLAN, None, self.path)['status'], 'unreadable')
        self.assertEqual(q.assess_session(self.fxb, PLAN, None, self.directory / 'absent.json')['status'], 'unreadable')

    def test_failure_on_another_platform_carries_the_verified_platform(self):
        recorded = self.here()
        recorded['platform']['sdk']['torch'] = '2.9.0+cpu'
        self.receipt(recorded)
        report = q.assess_session(self.fxb, PLAN, None, self.path)
        error = RuntimeError('SDK rejected the kernel')
        q.annotate_failure(error, report)
        self.assertIn('Not verified on this platform', '\n'.join(getattr(error, '__notes__', [])))
        verified = RuntimeError('same platform')
        q.annotate_failure(verified, q.assess_session(self.fxb, PLAN, None, None))
        self.assertEqual(getattr(verified, '__notes__', []), [])

    def test_calls_outside_the_verified_scope_are_noted_not_refused(self):
        self.receipt(self.here())
        report = q.assess_session(self.fxb, PLAN, None, self.path)
        self.assertIsNone(q.scope_notice(report, 'forward', 'cpu'))
        self.assertIn('not verified', q.scope_notice(report, 'forward', 'furiosa'))
        self.assertIn('not verified', q.scope_notice(report, 'other_entry', 'cpu'))

    def test_a_session_runs_even_when_the_receipt_describes_another_platform(self):
        # The consumer calls the real run path; the receipt only adds notes.
        recorded = self.here()
        recorded['platform']['consumer']['fxbx'] = '0.0.1'
        self.receipt(recorded)
        model = ExecutionFXB.__new__(ExecutionFXB)
        model.path, model.plan, model.weights, model._qualification_path = self.fxb, PLAN, {}, self.path
        model.qualification = None
        with self.assertWarns(RuntimeWarning):
            model._report_qualification()
        self.assertEqual(model.qualification['status'], 'different_platform')
        with patch.object(ExecutionFXB, '_run', return_value='ran') as run:
            self.assertEqual(model.run('forward', output_device='cpu'), 'ran')
            run.assert_called_once()
        with patch.object(ExecutionFXB, '_run', side_effect=ValueError('boom')):
            with self.assertRaises(ValueError) as caught:
                model.run('forward')
        self.assertTrue(any('Not verified on this platform' in n for n in getattr(caught.exception, '__notes__', [])))
