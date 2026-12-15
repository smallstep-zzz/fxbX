import contextlib
import base64,io,json,shlex,threading,time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
from fxbex.portal import ModelManager,handler,catalog_rows
from fxbex.service import PackageService,WorkerRequestError
from fxbex.lora import cli_selection

INFO={'supported':True,'adapters':[{'id':'style','default_scale':.8,'min_scale':0,'max_scale':1}], 'max_active':1}
CONFIG={'model':'test','method':'predict','example':{'prompt':'fox'},'lora':INFO,'default_loras':[]}
class FakeService:
    instances=[]
    def __init__(self,path,**options):self.path=path;self.options=options;self.loaded=False;self.process=None;self.context_limit=512;self.stopped=False;self.__class__.instances.append(self)
    def load(self,progress,*,loras=None):self.loaded=True;progress('loading','loading');return {'web_config':CONFIG}
    def stop(self):self.loaded=False;self.stopped=True
    def unload(self):self.stop()
    def cancel(self):self.stop()
    def web(self,operation,payload=None):return CONFIG if operation=='config' else {'result':payload}

class PortalTests(TestCase):
    def make(self):
        manager=ModelManager([{'id':'owner/a@v1','name':'a'},{'id':'owner/b@v1','name':'b'}],service_factory=FakeService,resolve=lambda value:'/tmp/'+value.split('/')[-1]+'.fxbx')
        self.addCleanup(manager.close);return manager
    def ready(self,manager,model='owner/a@v1'):
        manager.start(model);manager.thread.result(timeout=3);self.assertEqual(manager.snapshot()['phase'],'ready')
    def test_serve_offers_install_of_missing_packages_then_loads(self):
        missing={'diffusers':'0.41.0'}
        class Missing(FakeService):
            def load(self,progress,*,loras=None):
                if not self.__class__.installed:raise WorkerRequestError('missing',diagnostic={'code':'sdk_packages_missing','message':'missing','missing':missing})
                return super().load(progress,loras=loras)
        Missing.installed=False
        def install(error,stream):
            self.assertEqual(error.missing,missing);Missing.installed=True;return True
        manager=ModelManager([{'id':'owner/a@v1','name':'a'}],service_factory=Missing,resolve=lambda value:'/tmp/a.fxbx');self.addCleanup(manager.close)
        with patch('fxbex.portal.offer_install',install),patch('fxbex.portal.runtime_python',return_value=__import__('sys').executable):
            self.ready(manager)
        # declined or unsafe installs keep the original diagnostic
        Missing.installed=False
        other=ModelManager([{'id':'owner/a@v1','name':'a'}],service_factory=Missing,resolve=lambda value:'/tmp/a.fxbx');self.addCleanup(other.close)
        with patch('fxbex.portal.offer_install',return_value=False),patch('fxbex.portal.runtime_python',return_value=__import__('sys').executable):
            other.start('owner/a@v1');other.thread.result(timeout=3)
        self.assertEqual(other.snapshot()['phase'],'error');self.assertEqual(other.snapshot()['diagnostic']['code'],'sdk_packages_missing')

    def test_switch_unloads_only_owned_worker(self):
        manager=self.make();self.ready(manager);old=manager.service;self.ready(manager,'owner/b@v1')
        self.assertTrue(old.stopped);self.assertEqual(manager.current,'owner/b@v1')
        with self.assertRaises(ValueError):manager.start('/arbitrary/file')
    def test_active_request_prevents_switch_or_stop(self):
        manager=self.make();self.ready(manager);started=threading.Event();finish=threading.Event()
        def web(*args):started.set();finish.wait(3);return {}
        manager.service.web=web
        t=threading.Thread(target=lambda:manager.call('web','run',{}));t.start();self.assertTrue(started.wait(2))
        try:
            with self.assertRaises(ValueError):manager.start('owner/b@v1')
            with self.assertRaises(ValueError):manager.stop()
        finally:finish.set();t.join(3)
    def test_commands_restore_selection_and_use_resident_api(self):
        manager=self.make();self.ready(manager)
        result=manager.commands(manager.current,[{'id':'style','scale':.6}],{'prompt':"quote ' and 한글"},8000)
        self.assertEqual(shlex.split(result['serve']),['fxbx','serve','owner/a@v1','--port','8000','--lora','style=0.6'])
        compile(result['sample'],'<sample>','exec');self.assertIn('/demo/run',result['sample']);self.assertIn('0.6',result['sample'])
        with self.assertRaises(ValueError):manager.commands(manager.current,[{'id':'bad'}],{},8000)
        with self.assertRaises(ValueError):manager.commands('owner/b@v1',[{'id':'style'}],{},8000)
    def test_failed_start_can_retry(self):
        manager=self.make();manager.resolve=lambda value:(_ for _ in ()).throw(ValueError('bad package'))
        manager.start('owner/a@v1');manager.thread.result(timeout=3);self.assertEqual(manager.snapshot()['phase'],'error')
        manager.resolve=lambda value:'/tmp/model.fxbx';self.ready(manager)
    def test_bad_download_keeps_previous_worker(self):
        manager=self.make();self.ready(manager);old=manager.service
        def unavailable(value):
            raise OSError('download failed')
        manager.resolve=unavailable
        manager.start('owner/b@v1');manager.thread.result(timeout=3)
        status=manager.snapshot()
        self.assertEqual((status['phase'],status['model']),('ready','owner/a@v1'))
        self.assertIn('download failed',status['error'])
        self.assertEqual(status['diagnostic']['stage'],'download')
        self.assertFalse(old.stopped)
    def test_load_failure_restores_previous_model(self):
        manager=self.make();self.ready(manager);old=manager.service
        class BrokenService(FakeService):
            def load(self, progress, *, loras=None):
                raise RuntimeError('checkpoint unavailable')
        manager.factory=BrokenService
        manager.start('owner/b@v1');manager.thread.result(timeout=3)
        status=manager.snapshot()
        self.assertEqual((status['phase'],status['model']),('ready','owner/a@v1'))
        self.assertIs(manager.service,old)
        self.assertTrue(old.loaded)
        self.assertIn('checkpoint unavailable',status['error'])
        self.assertEqual(status['diagnostic']['stage'],'load')
    def test_same_origin_guard_and_portal_routes(self):
        manager=self.make();server=ThreadingHTTPServer(('127.0.0.1',0),handler(manager,0));t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
        self.addCleanup(t.join,3);self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        base=f'http://127.0.0.1:{server.server_port}'
        with urlopen(base+'/') as response:self.assertIn(b'manager/serve',response.read())
        with self.assertRaises(HTTPError) as early:urlopen(Request(base+'/v1/images/generations',json.dumps({'prompt':'x'}).encode(),{'Content-Type':'application/json'}))
        self.assertEqual(early.exception.code,400);self.assertIn('먼저 서빙',early.exception.read().decode())
        body=json.dumps({'model':'owner/a@v1'}).encode()
        with self.assertRaises(HTTPError) as denied:urlopen(Request(base+'/manager/serve',body,{'Origin':'https://evil.test','X-FXBX-Demo':'1'}))
        self.assertEqual(denied.exception.code,403)
        with urlopen(Request(base+'/manager/serve',body,{'X-FXBX-Demo':'1'})) as response:self.assertEqual(response.status,202)
        manager.thread.result(timeout=3)
        with urlopen(base+'/demo/config') as response:
            config=json.load(response)
            self.assertEqual(config['model'],'test')
            self.assertEqual(len(config['model_key']),64)
        with urlopen(base+'/v1/models/test') as response:
            card=json.load(response);self.assertEqual((card['id'],card['object'],card['owned_by']),('test','model','fxbx'));self.assertIsInstance(card['created'],int)
        with self.assertRaises(HTTPError) as missing:urlopen(base+'/v1/models/other')
        self.assertEqual(missing.exception.code,404);self.assertIn('model_not_found',missing.exception.read().decode())
        with urlopen(base+'/playground') as response:self.assertIn("frame-ancestors 'self'",response.headers['Content-Security-Policy'])
        with urlopen(base+'/diagnostics.js') as response:self.assertIn(b'renderDiagnostic',response.read())
        svg=b'<svg xmlns="http://www.w3.org/2000/svg"/>'
        with patch.object(FakeService,'web',lambda self,operation,payload=None:{'mime':'image/svg+xml','base64':base64.b64encode(svg).decode()}):
            with urlopen(base+'/demo/image/k') as response:
                self.assertEqual((response.headers.get_content_type(),response.read()),('image/svg+xml',svg))
                policy=response.headers['Content-Security-Policy']
        self.assertNotIn('script-src',policy);self.assertIn('sandbox',policy)
    def test_latest_release_selection(self):
        def row(version):return {'model':{'name':'a','source_repo':'owner/a','category':'Image Generation'},'release':{'version':version,'author_sha256':'hash'}}
        doc={'models':[row('old'),row('new')],'release_order':['owner/a@old#hash','owner/a@new#hash']}
        self.assertEqual(catalog_rows(doc)[0]['id'],'owner/a@new')
    def test_reviewed_prompt_follows_exact_weights_on_load_refresh_and_import(self):
        manager = self.make()
        identity = {'source_repo':'owner/style', 'source_revision':'a'*40, 'source_file':'weights.safetensors'}
        reviewed = 'A delivery robot holding a parcel on a rainy railway platform'
        manager.models[0]['recommendations'] = [{
            'repo':'owner/style', 'revision':'a'*40, 'filename':'weights.safetensors',
            'example_prompt':reviewed, 'trigger':'style',
        }]
        info = {**INFO, 'adapters':[
            {**INFO['adapters'][0], **identity, 'example_prompt':''},
            {**INFO['adapters'][0], **identity, 'id':'other-version', 'source_revision':'b'*40,
             'example_prompt':'An old portrait in a studio'},
            {**INFO['adapters'][0], **identity, 'id':'other-file', 'source_file':'other.safetensors'},
        ]}
        config = {**CONFIG, 'lora':info}
        class Service(FakeService):
            def load(self, progress, *, loras=None):
                self.loaded = True
                return {'web_config':config}
            def web(self, operation, payload=None):
                return {'config':config, 'loras':info, 'import':{'id':'style', 'lora':info}}[operation]
        manager.factory = Service
        self.ready(manager)
        for result in (manager.snapshot()['config']['lora'], manager.call('web','config')['lora'],
                       manager.call('web','loras'), manager.call('web','import',{})['lora']):
            rows = result['adapters']
            self.assertEqual(rows[0]['example_prompt'], reviewed)
            self.assertEqual(rows[0]['default_scale'], .8)
            self.assertEqual(rows[1]['example_prompt'], 'An old portrait in a studio')
            self.assertNotIn('example_prompt', rows[2])
        self.assertEqual(info['adapters'][0]['example_prompt'], '')
    def test_cli_gallery_and_default_lora(self):
        from fxbex.cli import main
        with patch('fxbex.portal.launch') as launch:
            self.assertEqual(main(['serve','--port','8100']),0);launch.assert_called_once_with(8100,initial=None,loras=[],load_options={})
        self.assertEqual(cli_selection(['style=.4']),[{'id':'style','scale':.4}])
        for values in (['style=nan'],['a','a']):
            with self.assertRaises(ValueError):cli_selection(values)

class TerminalProgress(TestCase):
    def test_serve_tells_the_terminal_while_loading_and_on_failure(self):
        class Slow(FakeService):
            def load(self,*args,**kwargs):
                time.sleep(0.2);return super().load(*args,**kwargs)
        class Broken(Slow):
            def load(self,*args,**kwargs):
                time.sleep(0.1);raise RuntimeError('boom')
        for service,expected in ((Slow,'NPU package ready: owner/a@v1'),(Broken,'모델 적재 실패: ')):
            out=io.StringIO()
            manager=ModelManager([{'id':'owner/a@v1','name':'a'}],service_factory=service,resolve=lambda value:'/tmp/a.fxbx')
            self.addCleanup(manager.close);manager.report_interval=0.03
            with contextlib.redirect_stdout(out),contextlib.redirect_stderr(out):
                manager.start('owner/a@v1');manager.thread.result(timeout=10)
            text=out.getvalue()
            self.assertIn('아직 요청을 받지 않습니다',text)
            # scripts detect readiness by this string, so it must not appear before the model is ready
            self.assertEqual(text.count('NPU package ready'),int(service is Slow))
            self.assertIn('s elapsed',text)
            self.assertIn(expected,text)


class SoftWorkerErrors(TestCase):
    def test_unexpected_worker_exit_is_fatal_and_reports_exit_code(self):
        service=PackageService('/tmp/model.fxbx')
        service.process=SimpleNamespace(stdin=io.StringIO(),stdout=io.StringIO(),wait=lambda:139,poll=lambda:139)
        service.log_path='/some/worker.log'
        with self.assertRaisesRegex(WorkerRequestError, 'exited \\(139\\)') as error:
            service._request({'action':'predict'})
        self.assertTrue(error.exception.fatal)
        self.assertEqual(error.exception.diagnostic['exit_code'],139)
        self.assertIsNone(service.process)

    def test_invalid_hub_request_does_not_terminate_loaded_model(self):
        service=PackageService('/tmp/model.fxbx');service.loaded=True
        service.process=SimpleNamespace(stdin=io.StringIO(),stdout=io.StringIO('@@FXBEX_RESPONSE@@{"ok":false,"fatal":false,"error":"invalid repository"}\n'))
        service.log=io.StringIO()
        with patch.object(service,'stop') as stop:
            with self.assertRaises(WorkerRequestError):service.web('search',{'query':'bad'})
            stop.assert_not_called()
        service.process=None;service.log=None

class LinuxWorkerLifetime(TestCase):
    def test_spawning_thread_survives_load_job(self):
        import subprocess,sys
        if not sys.platform.startswith('linux'):self.skipTest('Linux parent-death signal')
        class Service(FakeService):
            def load(self,progress,*,loras=None):
                self.process=subprocess.Popen([sys.executable,'-u','-c',"import ctypes,signal,time;ctypes.CDLL(None).prctl(1,signal.SIGTERM);print('ready',flush=True);time.sleep(20)"],stdout=subprocess.PIPE,text=True)
                assert self.process.stdout.readline().strip()=='ready';self.loaded=True;return {'web_config':CONFIG}
            def stop(self):
                if self.process:
                    if self.process.poll() is None:self.process.terminate()
                    self.process.wait(timeout=3);self.process.stdout.close()
                self.loaded=False
        manager=ModelManager([{'id':'owner/a@v1','name':'a'}],service_factory=Service,resolve=lambda p:'/tmp/model.fxbx')
        self.addCleanup(manager.close);manager.start('owner/a@v1');manager.thread.result(timeout=3)
        time.sleep(.1)
        self.assertIsNone(manager.service.process.poll())
        self.assertEqual(manager.snapshot()['phase'],'ready')

class RequestModelBinding(TestCase):
    def test_stale_sample_is_rejected_before_entering_worker(self):
        manager=ModelManager([{'id':'owner/a@v1','name':'a'}],service_factory=FakeService,resolve=lambda p:'/tmp/model.fxbx')
        self.addCleanup(manager.close);manager.start('owner/a@v1');manager.thread.result(timeout=3)
        with patch.object(manager.service,'web') as web:
            with self.assertRaises(ValueError):manager.call('web','run',{},expected_key='wrong-model')
            web.assert_not_called()
        self.assertEqual(manager.snapshot()['phase'],'ready')
