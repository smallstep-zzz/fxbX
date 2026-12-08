import hashlib,io,json,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from fxbex.cli import main
from fxbex.hub import resolve_package

class CacheCommands(unittest.TestCase):
 def setUp(self):
  p=patch('sys.stdin.isatty',return_value=False);p.start();self.addCleanup(p.stop)
 def test_cleanup_requires_confirmation_and_preserves_external_files(self):
  with tempfile.TemporaryDirectory() as d,patch('fxbex.settings.cache_root',return_value=Path(d)/'cache'):
   outside=Path(d)/'user.fxbex';outside.write_bytes(b'keep')
   cached=Path(d)/'cache/models/org/model/v1/model.fxbex';cached.parent.mkdir(parents=True);cached.write_bytes(b'cache')
   self.assertEqual(main(['cache','clear']),1);self.assertTrue(cached.exists())
   self.assertEqual(main(['cache','clear','--yes']),0)
   self.assertTrue(outside.exists());self.assertFalse(cached.exists())
 def test_refresh_forces_download_and_verifies_replacement(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);download=root/'download';download.write_bytes(b'fresh')
   target=root/'cache/models/org/model/v1/model.fxbex';target.parent.mkdir(parents=True);target.write_bytes(b'old')
   entry={'model':{'name':'fixture','source_repo':'org/model'},'release':{'version':'v1','artifact_url':'https://huggingface.co/org/release/resolve/'+'a'*40+'/model.fxbex','author_sha256':hashlib.sha256(b'fresh').hexdigest()}}
   def get(*args,**kwargs):self.assertTrue(kwargs['force_download']);return str(download)
   with patch('fxbex.settings.cache_root',return_value=root/'cache'),patch('fxbex.hub.urlopen',return_value=io.BytesIO(json.dumps({'models':[entry]}).encode())),patch.dict('sys.modules',{'huggingface_hub':SimpleNamespace(hf_hub_download=get)}):
    self.assertEqual(resolve_package('fixture',refresh=True),target.resolve())
    self.assertEqual(target.read_bytes(),b'fresh')


class CacheListRemove(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);d=Path(self.tmp.name)
  self.root=d/'cache/models';self.hub=d/'hf/hub'
  for p in (patch('sys.stdin.isatty',return_value=False),patch('fxbex.settings.cache_root',return_value=d/'cache'),patch('fxbex.cache.hf_hub_cache',return_value=self.hub),
            patch('fxbex.cache._catalog_release',return_value=None)):
   p.start();self.addCleanup(p.stop)
 def hf(self,repo,rev,name,data):
  blob=self.hub/('models--'+repo.replace('/','--'))/'blobs'/hashlib.sha256(data).hexdigest();blob.parent.mkdir(parents=True,exist_ok=True);blob.write_bytes(data)
  snap=self.hub/('models--'+repo.replace('/','--'))/'snapshots'/rev/name;snap.parent.mkdir(parents=True,exist_ok=True)
  snap.symlink_to(os.path.relpath(blob,snap.parent));return snap,blob
 def model(self,org,name,version,originals,size=1000):
  import zipfile
  buf=io.BytesIO()
  with zipfile.ZipFile(buf,'w') as z:
   z.writestr('original_checkpoint.json',json.dumps({'repo':'org/orig','revision':'b'*40,'files':{f:'0'*64 for f in originals}}))
   z.writestr('pad',os.urandom(size))
  snap,blob=self.hf('rel/'+name,'a'*40,f'{version}/{name}.fxbx',buf.getvalue())
  folder=self.root/org/name/version;folder.mkdir(parents=True);os.link(blob,folder/f'{name}.fxbx')
  return folder,snap,blob
 def test_list_is_a_table_and_counts_linked_files_once(self):
  self.hf('org/orig','b'*40,'s1.safetensors',b'x'*5000)
  self.model('Org','M1','v1',['s1.safetensors'])
  out=io.StringIO()
  from contextlib import redirect_stdout
  with redirect_stdout(out):self.assertEqual(main(['cache','list']),0)
  text=out.getvalue();self.assertIn('MODEL',text);self.assertIn('Org/M1',text);self.assertIn('v1',text);self.assertIn('4.9K',text)
  from fxbex.cache import scan
  _,_,rows=scan();r=rows[0];self.assertEqual(len(r['hf_package']),1);self.assertEqual(r['original_bytes'],5000)
  self.assertLess(r['package_bytes'],2*1300)   # the package and its HF blob are one file
  with redirect_stdout(io.StringIO()) as j:self.assertEqual(main(['cache','list','--json']),0)
  self.assertEqual(json.loads(j.getvalue())['models'][0]['model'],'Org/M1')
 def test_remove_needs_yes_and_keeps_originals_another_model_uses(self):
  shared,shared_blob=self.hf('org/orig','b'*40,'s1.safetensors',b'x'*50)
  only,only_blob=self.hf('org/orig','b'*40,'s2.safetensors',b'y'*50)
  f1,snap1,blob1=self.model('Org','M1','v1',['s1.safetensors','s2.safetensors'])
  f2,_,_=self.model('Org','M2','v1',['s1.safetensors'])
  from contextlib import redirect_stdout
  with redirect_stdout(io.StringIO()):
   self.assertEqual(main(['cache','remove','M1']),1)
   self.assertTrue(f1.exists())
   self.assertEqual(main(['cache','remove','Org/M1@v1','--yes']),0)
  self.assertFalse(f1.exists());self.assertFalse(snap1.exists() or snap1.is_symlink());self.assertFalse(blob1.exists())
  self.assertFalse(only_blob.exists());self.assertTrue(shared_blob.exists() and shared.exists());self.assertTrue(f2.exists())
  with redirect_stdout(io.StringIO()):self.assertNotEqual(main(['cache','remove','Nope','--yes']),0)

 def test_remove_asks_y_or_n_on_a_terminal(self):
  self.hf('org/orig','b'*40,'s1.safetensors',b'x'*50)
  f1,_,_=self.model('Org','M1','v1',['s1.safetensors'])
  from contextlib import redirect_stdout
  with patch('sys.stdin.isatty',return_value=True),redirect_stdout(io.StringIO()) as out:
   with patch('builtins.input',return_value='') as ask:self.assertEqual(main(['cache','remove','M1']),1)
   self.assertIn('[y/N]',ask.call_args[0][0]);self.assertTrue(f1.exists())
   with patch('builtins.input',return_value='y'):self.assertEqual(main(['cache','remove','M1']),0)
  self.assertFalse(f1.exists());self.assertIn('Removed Org/M1@v1',out.getvalue())
 def test_clear_asks_on_a_terminal(self):
  f1,_,_=self.model('Org','M1','v1',[])
  from contextlib import redirect_stdout
  with patch('sys.stdin.isatty',return_value=True),redirect_stdout(io.StringIO()):
   with patch('builtins.input',return_value='n'):self.assertEqual(main(['cache','clear']),1)
   self.assertTrue(f1.exists())
   with patch('builtins.input',return_value='yes'):self.assertEqual(main(['cache','clear']),0)
  self.assertFalse(f1.exists())
