import hashlib,io,json,sys,tempfile,unittest,os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from fxbex.hub import resolve_package
from fxbex.schema import resolve_sample
class Hub(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.old=os.getcwd();os.chdir(self.tmp.name)
  self.addCleanup(self.tmp.cleanup);self.addCleanup(os.chdir,self.old)
  self.cache=patch('fxbex.settings.cache_root',return_value=Path.cwd());self.cache.start();self.addCleanup(self.cache.stop)

 def test_pinned_download_and_hash(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'m.fxbex';p.write_bytes(b'package')
   entry={'model':{'name':'Model','source_repo':'org/model'},'release':{'version':'v1','artifact_url':'https://huggingface.co/org/release/resolve/'+'a'*40+'/model.fxbex','author_sha256':hashlib.sha256(b'package').hexdigest()}}
   def response():return io.BytesIO(json.dumps({'models':[entry]}).encode())
   def download(repo,file,revision,**kwargs):
    self.assertEqual(revision,'a'*40);return str(p)
   with patch('fxbex.hub.urlopen',side_effect=lambda *a,**k:response()),patch.dict(sys.modules,{'huggingface_hub':SimpleNamespace(hf_hub_download=download)}):
    self.assertEqual(resolve_package('org/model@v1').read_bytes(),b'package')
    self.assertEqual(resolve_package('./org/model@v1').read_bytes(),b'package')
    self.assertEqual(resolve_package('./org/model').read_bytes(),b'package')
    (Path('models/org/model/v1')/'model.fxbex').unlink()
    p.write_bytes(b'changed')
    with self.assertRaisesRegex(ValueError,'checksum'):resolve_package('org/model')
 def test_download_is_hard_linked_not_copied_on_the_same_disk(self):
  payload=Path('hf-blob');payload.write_bytes(b'fixture')
  entry={'model':{'name':'M','source_repo':'org/M'},'release':{'version':'v1','artifact_url':'https://huggingface.co/org/r/resolve/'+'a'*40+'/m.fxbx','author_sha256':hashlib.sha256(b'fixture').hexdigest()}}
  with patch('fxbex.hub.urlopen',side_effect=lambda *a,**k:io.BytesIO(json.dumps({'models':[entry]}).encode())),patch.dict(sys.modules,{'huggingface_hub':SimpleNamespace(hf_hub_download=lambda *a,**k:str(payload))}):
   target=resolve_package('org/M@v1')
   self.assertEqual(target.read_bytes(),b'fixture')
   self.assertTrue(os.path.samefile(target,payload))
   with patch('fxbex.hub.os.link',side_effect=OSError('cross-device')):
    target.unlink();copied=resolve_package('org/M@v1')
   self.assertEqual(copied.read_bytes(),b'fixture');self.assertFalse(os.path.samefile(copied,payload))
 def test_assets_are_explicit_and_confined(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'image.png').write_bytes(b'fixture')
   c={'example_input':{'image':{'$asset':'image.png'},'prompt':'image.png'}}
   r=resolve_sample(c,root,{'files':{'image.png':{}}})
   self.assertEqual(r['image'],str((root/'image.png').resolve()));self.assertEqual(r['prompt'],'image.png')
   with self.assertRaises(ValueError):resolve_sample(c,root,{'files':{}})

 def test_missing_file_paths_do_not_trigger_download(self):
  with patch('fxbex.hub.urlopen') as network:
   for path in ('./missing.fxbex','../org/model','/missing/org/model'):
    with self.assertRaises(FileNotFoundError):resolve_package(path)
   network.assert_not_called()
 def test_local_file_precedes_catalog(self):
  with tempfile.TemporaryDirectory() as d,patch('fxbex.hub.urlopen') as network:
   path=Path(d)/'model';path.write_bytes(b'local')
   self.assertEqual(resolve_package(path),path.resolve());network.assert_not_called()

 def test_version_selection_and_legacy(self):
  base=Path('org/model');base.mkdir(parents=True)
  (base/'model.fxbex').write_bytes(b'legacy')
  for version in ('opt1','opt2'):
   folder=base/version;folder.mkdir();(folder/'model.fxbex').write_bytes(version.encode())
  with patch('fxbex.hub.urlopen') as network:
   self.assertEqual(resolve_package('./org/model').read_bytes(),b'opt2')
   self.assertEqual(resolve_package('org/model@opt2').read_bytes(),b'opt2')
   network.assert_not_called()
  (base/'model.fxbex').unlink()
  self.assertIn(resolve_package('./org/model').read_bytes(),(b'opt1',b'opt2'))
  with self.assertRaises(ValueError):resolve_package('org/model@../bad')

 def test_download_uses_canonical_model_filename(self):
  with tempfile.TemporaryDirectory() as d:
   payload=Path(d)/'download';payload.write_bytes(b'fixture')
   entry={'model':{'name':'Readable alias','source_repo':'org/QwenName'},'release':{'version':'opt2','artifact_url':'https://huggingface.co/org/model/resolve/'+'a'*40+'/model.fxbex','author_sha256':hashlib.sha256(b'fixture').hexdigest()}}
   with patch('fxbex.hub.urlopen',side_effect=lambda *a,**k:io.BytesIO(json.dumps({'models':[entry]}).encode())),patch.dict(sys.modules,{'huggingface_hub':SimpleNamespace(hf_hub_download=lambda *a,**k:str(payload))}):
    expected=(Path('models/org/QwenName/opt2/QwenName.fxbex')).resolve()
    self.assertEqual(resolve_package('Readable alias'),expected)
    self.assertEqual(resolve_package('Readable alias'),expected)

 def test_latest_file_in_folder_and_short_local_name(self):
  root=Path('org/short');(root/'old').mkdir(parents=True);(root/'new').mkdir()
  old=root/'old/old.fxbex';new=root/'new/new.fxbex';old.write_bytes(b'old');new.write_bytes(b'new')
  os.utime(old,ns=(100,100));os.utime(new,ns=(200,200))
  self.assertEqual(resolve_package(root),new.resolve())
  with patch('fxbex.hub.urlopen',side_effect=OSError('offline')):
   self.assertEqual(resolve_package('short'),new.resolve())
  self.assertEqual(resolve_package('short@old'),old.resolve())

 def test_short_remote_id_uses_registration_order(self):
  from fxbex.hub import catalog_matches
  a={'model':{'name':'Display','source_repo':'org/short'},'release':{'version':'opt9','author_sha256':'a'}}
  b={'model':{'name':'Display','source_repo':'org/short'},'release':{'version':'opt10','author_sha256':'b'}}
  c={'models':[b,a],'release_order':['org/short@opt9#a','org/short@opt10#b']}
  self.assertEqual(catalog_matches(c,'short'),[b])
  self.assertEqual(catalog_matches(c,'short','opt9'),[a])

 def test_catalog_latest_beats_newly_touched_old_local_release(self):
  root=Path('models/org/short')
  old=root/'old/short.fxbex';new=root/'current/short.fxbex'
  for p,data in [(old,b'old'),(new,b'current')]:
   p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
  os.utime(old,ns=(999999999999,999999999999));os.utime(new,ns=(1,1))
  def entry(version,data):
   return {'model':{'name':'Display','source_repo':'org/short'},'release':{'version':version,'artifact_url':'https://huggingface.co/org/release/resolve/'+'a'*40+'/model.fxbex','author_sha256':hashlib.sha256(data).hexdigest()}}
  a,b=entry('old',b'old'),entry('current',b'current')
  catalog={'models':[a,b],'release_order':['org/short@old#'+a['release']['author_sha256'],'org/short@current#'+b['release']['author_sha256']]}
  with patch('fxbex.hub.urlopen',side_effect=lambda *a,**k:io.BytesIO(json.dumps(catalog).encode())),patch.dict(sys.modules,{'huggingface_hub':SimpleNamespace(hf_hub_download=lambda *a,**k:self.fail('already installed current release must not download'))}):
   self.assertEqual(resolve_package('short'),new.resolve())
   self.assertEqual(resolve_package('org/short'),new.resolve())
   self.assertEqual(resolve_package('./models/org/short'),old.resolve())
   self.assertEqual(resolve_package(root),old.resolve())
   self.assertEqual(resolve_package('./models/org/short@old'),old.resolve())

 def test_catalog_checksum_failure_does_not_fall_back_to_older_local(self):
  root=Path('models/org/short/current');root.mkdir(parents=True);(root/'short.fxbex').write_bytes(b'changed')
  entry={'model':{'name':'Display','source_repo':'org/short'},'release':{'version':'current','artifact_url':'https://huggingface.co/org/release/resolve/'+'a'*40+'/model.fxbex','author_sha256':'b'*64}}
  with patch('fxbex.hub.urlopen',return_value=io.BytesIO(json.dumps({'models':[entry]}).encode())):
   with self.assertRaisesRegex(ValueError,'checksum'):resolve_package('short')


class MergedSidecar(unittest.TestCase):
 def test_sidecar_is_fetched_from_the_pinned_commit_and_extracted(self):
  import zipfile
  from fxbex.hub import _fetch_merged
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);target=root/'m.fxbx';target.write_bytes(b'pkg');archive=root/'s.zip'
   with zipfile.ZipFile(archive,'w') as z:z.writestr('manifest.json','{}');z.writestr('g0.bin',b'x')
   calls=[]
   def download(repo,file,revision,**k):calls.append((repo,file,revision));return str(archive)
   _fetch_merged(download,'org/r','dir/m.fxbx','a'*40,target,False)
   self.assertEqual(calls,[('org/r','dir/m.fxbx.merged.zip','a'*40)])
   self.assertEqual((root/'m.fxbx.merged'/'g0.bin').read_bytes(),b'x')
 def test_absent_or_unsafe_sidecar_is_skipped(self):
  import zipfile
  from fxbex.hub import _fetch_merged
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);target=root/'m.fxbx';target.write_bytes(b'pkg')
   def missing(*a,**k):raise FileNotFoundError('404')
   _fetch_merged(missing,'org/r','m.fxbx','a'*40,target,False)
   bad=root/'bad.zip'
   with zipfile.ZipFile(bad,'w') as z:z.writestr('manifest.json','{}');z.writestr('../escape','x')
   _fetch_merged(lambda *a,**k:str(bad),'org/r','m.fxbx','a'*40,target,False)
   _fetch_merged(lambda *a,**k:str(target),'org/r','m.fxbx','a'*40,target,False)  # not a zip
   self.assertFalse((root/'m.fxbx.merged').exists());self.assertFalse((root/'escape').exists())



class Companions(unittest.TestCase):
 def test_sample_is_fetched_beside_the_package(self):
  from fxbex.hub import _fetch_companions
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);target=root/'m.fxbx';target.write_bytes(b'pkg');src=root/'src';src.write_bytes(b'sample')
   calls=[]
   def download(repo,file,revision,**k):calls.append(file);return str(src)
   _fetch_companions(download,'org/r','dir/m.fxbx','a'*40,target,False)
   self.assertEqual(calls,['dir/m.fxbx.sample.safetensors'])
   self.assertEqual((root/'m.fxbx.sample.safetensors').read_bytes(),b'sample')
   def missing(*a,**k):raise FileNotFoundError('404')
   other=root/'n.fxbx';other.write_bytes(b'pkg');_fetch_companions(missing,'org/r','n.fxbx','a'*40,other,False)
   self.assertFalse((root/'n.fxbx.sample.safetensors').exists())


class OriginalCheckpoint(unittest.TestCase):
 def test_pinned_original_is_verified_and_cast_at_load(self):
  import torch
  from safetensors.torch import save_file
  from fxbex.hub import original_checkpoint
  from fxbex.checkpoint import SafeTensorWeights
  with tempfile.TemporaryDirectory() as d:
   original=Path(d)/'model.safetensors'
   save_file({'enc.query.weight':torch.ones(2,2),'unused':torch.zeros(1)},str(original))
   source={'repo':'org/orig','revision':'b'*40,'files':{'model.safetensors':hashlib.sha256(original.read_bytes()).hexdigest()}}
   calls=[]
   def download(repo,file,revision,**k):calls.append((repo,file,revision));return str(original)
   path=original_checkpoint(source,download=download)
   self.assertEqual(calls,[('org/orig','model.safetensors','b'*40)])
   weights=SafeTensorWeights(path,names={'enc.query.weight':'enc.query.weight'})
   weights.validate({'enc.query.weight':{'shape':[2,2],'stride':[2,1],'dtype':'bfloat16','checkpoint_dtype':'float32'}})
   self.assertEqual(weights['enc.query.weight'].dtype,torch.bfloat16)
   with self.assertRaisesRegex(ValueError,'differs'):
    SafeTensorWeights(path,names={'enc.query.weight':'enc.query.weight'}).validate(
     {'enc.query.weight':{'shape':[2,2],'stride':[2,1],'dtype':'bfloat16'}})
   bad=dict(source,files={'model.safetensors':'0'*64})
   with self.assertRaisesRegex(ValueError,'checksum'):original_checkpoint(bad,download=download)

 def test_every_shard_is_hashed_and_the_corrupt_one_is_named(self):
  from fxbex.hub import original_checkpoint
  with tempfile.TemporaryDirectory() as d:
   files={f'model-{i}-of-5.safetensors':bytes([i])*1000 for i in range(4)}
   files['model.safetensors.index.json']=b'{}'
   for name,data in files.items():(Path(d)/name).write_bytes(data)
   hashes={name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
   source={'repo':'org/orig','revision':'b'*40,'files':hashes}
   download=lambda repo,file,revision,**k:str(Path(d)/file)
   self.assertEqual(original_checkpoint(source,download=download),Path(d))
   with self.assertRaisesRegex(ValueError,'model-2-of-5'):
    original_checkpoint(dict(source,files=dict(hashes,**{'model-2-of-5.safetensors':'0'*64})),download=download)

 def test_a_single_pytorch_original_is_verified_and_read_safely(self):
  import torch
  from fxbex.hub import original_checkpoint
  from fxbex.checkpoint import SafeTensorWeights
  with tempfile.TemporaryDirectory() as d:
   original=Path(d)/'model.ckpt'
   torch.save({'enc.query.weight':torch.ones(2,2),'unused':torch.zeros(1)},original)
   source={'repo':'org/orig','revision':'b'*40,'files':{'model.ckpt':hashlib.sha256(original.read_bytes()).hexdigest()}}
   path=original_checkpoint(source,download=lambda repo,file,revision,**k:str(original))
   self.assertEqual(path,original)
   weights=SafeTensorWeights(path,names={'enc.query.weight':'enc.query.weight'})
   weights.validate({'enc.query.weight':{'shape':[2,2],'stride':[2,1],'dtype':'bfloat16','checkpoint_dtype':'float32'}})
   value=weights['enc.query.weight']
   self.assertEqual((value.dtype,weights.loaded_tensors),(torch.bfloat16,1))
   self.assertTrue(torch.equal(value,torch.ones(2,2,dtype=torch.bfloat16)))
   two=dict(source,files={'model.ckpt':source['files']['model.ckpt'],'model.safetensors':'0'*64})
   with self.assertRaisesRegex(ValueError,'exactly one file'):
    original_checkpoint(two,download=lambda repo,file,revision,**k:str(original if file=='model.ckpt' else Path(d)/'x'))

 def test_a_pytorch_original_must_hold_only_tensors(self):
  import torch
  from fxbex.checkpoint import SafeTensorWeights
  with tempfile.TemporaryDirectory() as d:
   torch.save({'state_dict':{'w':torch.ones(2)},'epoch':3},Path(d)/'nested.pt')
   self.assertEqual(list(SafeTensorWeights(Path(d)/'nested.pt')),['w'])
   torch.save({'w':torch.ones(2),'step':3},Path(d)/'mixed.pt')
   with self.assertRaisesRegex(ValueError,'flat'):SafeTensorWeights(Path(d)/'mixed.pt')

 def test_row_slices_and_package_tensors_bind_with_the_original(self):
  import torch
  from safetensors.torch import save_file
  from fxbex.checkpoint import SafeTensorWeights
  with tempfile.TemporaryDirectory() as d:
   original=Path(d)/'model.safetensors';qkv=torch.randn(6,2)
   save_file({'attn.in_proj_weight':qkv},str(original))
   weights=SafeTensorWeights(original,names={'attn.in_proj_weight[2:4]':'attn.in_proj_weight'},
                             extra={'net.inv_freq':torch.arange(2,dtype=torch.float32)})
   weights.validate({'attn.in_proj_weight[2:4]':{'shape':[2,2],'stride':[2,1],'dtype':'bfloat16','checkpoint_dtype':'float32',
                                                 'checkpoint_key':'attn.in_proj_weight','checkpoint_slice':[2,4]},
                     'net.inv_freq':{'shape':[2],'stride':[1],'dtype':'float32','package_tensor':True}})
   self.assertTrue(torch.equal(weights['attn.in_proj_weight[2:4]'],qkv[2:4].bfloat16()))
   self.assertTrue(torch.equal(weights['net.inv_freq'],torch.arange(2.)))
   with self.assertRaisesRegex(ValueError,'out of range'):
    SafeTensorWeights(original,names={'x':'attn.in_proj_weight'}).validate(
     {'x':{'shape':[2,2],'stride':[2,1],'dtype':'float32','checkpoint_slice':[5,7]}})
