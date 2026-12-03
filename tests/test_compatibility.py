import unittest
from unittest.mock import patch
from fxbex.runtime import package_compatibility
class Compatibility(unittest.TestCase):
 def test_manifest_dependency_is_queried_even_outside_sdk_summary(self):
  with patch('fxbex.runtime.environment',return_value={}),patch('fxbex.runtime.installed_version',return_value='0.41.0') as version:
   self.assertEqual(package_compatibility({'compatibility':{'packages':{'diffusers':'0.41.0'}}}),[])
   version.assert_called_once_with('diffusers')
 def test_transformers_minor_is_warning(self):
  with patch('fxbex.runtime.environment',return_value={'transformers':'5.22.1'}):
   self.assertEqual(len(package_compatibility({'compatibility':{'packages':{'transformers':'5.20.2'}}})),1)
 def test_version_differences_warn_by_default(self):
  for name,expected,current in [('torch','2.10','2.11'),('furiosa-torch','2026.4','2026.5'),('transformers','5.20','6.0')]:
   with self.subTest(name=name), patch('fxbex.runtime.environment',return_value={name:current}):
    self.assertIn('attempting execution',package_compatibility({'compatibility':{'packages':{name:expected}}})[0])

 def test_edf_requires_runtime_but_not_compiler(self):
  from importlib.metadata import PackageNotFoundError
  from fxbex.compatibility import check_edf_versions
  with patch('importlib.metadata.version', side_effect=PackageNotFoundError):
   check_edf_versions({'furiosa-tcc':'2026.4.0'}, ValueError)
   with self.assertRaisesRegex(ValueError,'Missing required runtime package: furiosa-torch'):
    check_edf_versions({'furiosa-torch':'2026.4.0'}, ValueError)

 def test_opt_in_reports_version_mismatch(self):
  manifest={'compatibility':{'packages':{'furiosa-tcc':'2026.4.0'}}}
  with patch('fxbex.runtime.environment',return_value={'furiosa-tcc':'2026.4.1'}):
   notices=package_compatibility(manifest,allow_sdk_mismatch=True)
   self.assertIn('attempting execution',notices[0])

 def test_opt_in_still_reports_all_missing_packages(self):
  manifest={'compatibility':{'packages':{'furiosa-tcc':'2026.4.0','torch':'2.10.0+cpu'}}}
  with patch('fxbex.runtime.environment',return_value={}), patch('fxbex.runtime.installed_version',return_value=None):
   with self.assertRaisesRegex(ValueError,'Python .*furiosa-tcc==2026.4.0, torch==2.10.0'):
    package_compatibility(manifest,allow_sdk_mismatch=True)

 def test_observed_qwen_crash_combination_is_blocked(self):
  versions={'furiosa-torch':'2026.4.0','torch':'2.10.0+cpu','transformers':'5.22.1'}
  with patch('fxbex.runtime.environment',return_value=versions),patch('sys.version_info',(3,11,0)):
   with self.assertRaisesRegex(ValueError,'Known unstable'):
    package_compatibility({'model':{'name':'RedHatAI/Qwen3.5-9B-FP8-dynamic'},'compatibility':{'packages':{}}},allow_sdk_mismatch=True)


class MergedSidecarSDK(unittest.TestCase):
    def check(self, recorded, installed):
        from fxbex.execution_fxb import _merged_sdk_matches
        return _merged_sdk_matches(recorded, installed.__getitem__)

    def test_tcc_patch_release_is_accepted(self):
        self.assertTrue(self.check({'furiosa-torch': '2026.4.0', 'furiosa-tcc': '2026.4.1'},
                                   {'furiosa-torch': '2026.4.0', 'furiosa-tcc': '2026.4.0'}))

    def test_tcc_minor_release_is_rejected(self):
        self.assertFalse(self.check({'furiosa-tcc': '2026.5.0'}, {'furiosa-tcc': '2026.4.0'}))

    def test_furiosa_torch_must_match_exactly(self):
        self.assertFalse(self.check({'furiosa-torch': '2026.4.1'}, {'furiosa-torch': '2026.4.0'}))


class ReplayPlatform(unittest.TestCase):
    """The Runnable replay check accepts a newer glibc of the same major, nothing else."""
    def differs(self, recorded, current):
        from fxbex.replay import _differences, _runtime_identity
        return _differences(_runtime_identity({'platform': recorded}), _runtime_identity({'platform': current}))

    def test_newer_glibc_is_accepted(self):
        self.assertEqual(self.differs('Linux-6.8.0-1-x86_64-with-glibc2.35', 'Linux-6.8.0-9-x86_64-with-glibc2.39'), [])

    def test_older_glibc_is_rejected(self):
        self.assertEqual(self.differs('Linux-6.8.0-1-x86_64-with-glibc2.39', 'Linux-6.8.0-1-x86_64-with-glibc2.35'), ['platform'])

    def test_other_major_kernel_or_arch_is_rejected(self):
        self.assertEqual(self.differs('Linux-6.8.0-1-x86_64-with-glibc2.35', 'Linux-6.8.0-1-x86_64-with-glibc3.0'), ['platform'])
        self.assertEqual(self.differs('Linux-6.8.0-1-x86_64-with-glibc2.35', 'Linux-6.9.0-1-x86_64-with-glibc2.39'), ['platform'])
        self.assertEqual(self.differs('Linux-6.8.0-1-x86_64-with-glibc2.35', 'Linux-6.8.0-1-aarch64-with-glibc2.39'), ['platform'])
