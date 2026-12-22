import json
from http.server import HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from fxbex.server import serve


class BrowserDemoTest(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def start(self, method, example, *, predict=None, chat=None):
        session = SimpleNamespace(
            adapter=SimpleNamespace(chat=chat),
            manifest={'model': {'name': 'test-model'}, 'files': {'sample.png': {}},
                      'io_contract': {'method': method, 'example_input': example}},
            root=self.root, report_dir=self.root / 'reports', predict=predict, chat=chat,
        )
        session.report_dir.mkdir()
        with patch('fxbex.server.HTTPServer') as factory, patch('builtins.print'):
            serve(session, 0)
        server = HTTPServer(('127.0.0.1', 0), factory.call_args.args[1])
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(worker.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f'http://127.0.0.1:{server.server_port}'
        return session

    def request(self, path, payload=None, *, demo=True):
        headers = {'Content-Type': 'application/json'}
        if demo:
            headers['X-FXBX-Demo'] = '1'
        data = None if payload is None else json.dumps(payload).encode()
        return urlopen(Request(self.base + path, data, headers), timeout=5)

    def test_browser_chat_and_session_reuse(self):
        sample = {'messages': [{'role': 'user', 'content': 'Hi'}], 'max_new_tokens': 7}
        chat = Mock(side_effect=[{'text': 'one'}, {'text': 'two'}])
        self.start('chat', sample, chat=chat)
        with self.request('/') as page:
            self.assertEqual(page.headers.get_content_type(), 'text/html')
            self.assertIn(b'/demo/run', page.read())
        with self.request('/demo/config') as config:
            body = json.load(config)
            self.assertEqual(body['example'], sample)
            self.assertIs(body['auto_max_tokens'], False)
        for expected in ('one', 'two'):
            with self.request('/demo/run', sample) as result:
                self.assertEqual(json.load(result)['result'], {'text': expected})
        self.assertEqual(chat.call_count, 2)
        chat.assert_called_with(sample['messages'], 7)
        # no limit in the request: the package chooses (a fixed 32 left reasoning models with an empty answer)
        chat.side_effect = [{'text': 'three'}]
        with self.request('/demo/run', {'messages': sample['messages']}):pass
        chat.assert_called_with(sample['messages'], None)

    def test_page_may_only_reach_itself_and_the_github_skill_hosts(self):
        self.start('chat', {'messages': [{'role': 'user', 'content': 'Hi'}]}, chat=Mock())
        with self.request('/') as page:
            policy = dict(part.strip().split(' ', 1) for part in page.headers['Content-Security-Policy'].split(';') if ' ' in part.strip())
            body = page.read()
        self.assertEqual(policy['connect-src'], "'self' https://raw.githubusercontent.com https://api.github.com")
        self.assertIn(b'/v1/chat/completions', body)  # chat is read as a stream

    def test_decision_values_and_browser_request_guard(self):
        sample = {'state': 'duplicate charge', 'questions': {'team': {'type': 'choice'}}}
        predict = Mock(return_value={'answers': {'team': {'choice': 'billing', 'probabilities': {'billing': 0.9}}}})
        self.start('predict', sample, predict=predict)
        with self.assertRaises(HTTPError) as denied:
            self.request('/demo/run', sample, demo=False)
        self.assertEqual(denied.exception.code, 403)
        with self.request('/demo/run', sample) as result:
            self.assertEqual(json.load(result)['result'], predict.return_value)
        predict.assert_called_once_with(sample)

    def test_image_result_and_packaged_asset(self):
        png = (Path(__file__).resolve().parents[1] / 'examples/web/color-shapes.png').read_bytes()
        sample = {'image': {'$asset': 'sample.png'}}
        (self.root / 'sample.png').write_bytes(png)
        output = self.root / 'reports/result.png'
        predict = Mock(return_value={'image_path': str(output)})
        self.start('predict', sample, predict=predict)
        output.write_bytes(png)
        with self.request('/demo/run', sample) as result:
            image_url = json.load(result)['image_url']
        with self.request(image_url) as result:
            self.assertEqual(result.headers.get_content_type(), 'image/png')
            self.assertEqual(result.read(), png)
        predict.assert_called_once_with({'image': str(self.root / 'sample.png')})
        predict.return_value = {'image_path': str(self.root / 'sample.png')}
        with self.request('/demo/run', sample) as result:
            self.assertNotIn('image_url', json.load(result))
        with self.assertRaises(HTTPError) as invalid:
            self.request('/demo/run', {'image': {'$asset': '../sample.png'}})
        self.assertEqual(invalid.exception.code, 400)

    def test_svg_result_is_shown_as_an_image_without_scripts(self):
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8" fill="red"/></svg>'
        output = self.root / 'reports/result.svg'
        predict = Mock(return_value={'svg': svg.decode(), 'image_path': str(output)})
        self.start('predict', {'image': 'x.png'}, predict=predict)
        output.write_bytes(svg)
        with self.request('/demo/run', {'image': 'x.png'}) as result:
            response = json.load(result)
        self.assertEqual(response['image_type'], 'image/svg+xml')
        with self.request(response['image_url']) as result:
            self.assertEqual(result.headers.get_content_type(), 'image/svg+xml')
            self.assertEqual(result.read(), svg)
            policy = result.headers['Content-Security-Policy']
        # opened directly, a generated SVG must not run scripts or load anything
        self.assertIn("default-src 'none'", policy)
        self.assertNotIn('script-src', policy)
        self.assertIn('sandbox', policy)

    def test_uploaded_image_reaches_the_model_as_a_file_and_non_images_are_refused(self):
        import base64
        png = b'\x89PNG\r\n\x1a\n' + b'\0' * 2_000_000  # larger than the old 1 MiB-ish body limit once encoded
        session = self.start('predict', {'image': 'x.png'}, predict=Mock(return_value={}))
        upload = {'$upload': 'data:image/png;base64,' + base64.b64encode(png).decode()}
        with self.request('/demo/run', {'image': upload, 'max_new_tokens': 8}):
            pass
        sent = Path(session.predict.call_args.args[0]['image'])
        self.assertTrue(sent.is_relative_to(Path(session.report_dir).resolve()))
        self.assertEqual(sent.suffix, '.png')
        self.assertEqual(sent.read_bytes(), png)
        for bad in ('data:image/png;base64,' + base64.b64encode(b'<svg/>').decode(), 'data:text/html;base64,PGI+',
                    'data:image/png;base64,***'):
            with self.assertRaises(HTTPError) as refused:
                self.request('/demo/run', {'image': {'$upload': bad}})
            self.assertEqual(refused.exception.code, 400)

    def test_browser_manages_output_path_and_reports_capabilities(self):
        sample={'prompt':'fox','output':'/outside/result.png'}
        session=self.start('predict',sample,predict=Mock(return_value={}))
        session.manifest['io_contract']['inputs']={'output':{'type':'path'}}
        with self.request('/demo/config') as response:
            self.assertFalse(json.load(response)['lora']['supported'])
        with self.request('/demo/run',sample):pass
        actual=session.predict.call_args.args[0]
        self.assertTrue(Path(actual['output']).is_relative_to(session.report_dir))
        self.assertTrue(actual['output'].endswith('.png'))

    def test_lora_refresh_endpoint_reads_current_catalog_without_inference(self):
        session=self.start('predict',{'prompt':'fox'},predict=Mock(return_value={}))
        session.adapter.lora_catalog=lambda:[{'id':'style','name':'Style','trigger_words':['toy_face'],'example_prompt':'toy_face, portrait'}]
        session.adapter.apply_loras=lambda selected:None
        with self.request('/demo/loras') as response:
            self.assertEqual(response.headers['Cache-Control'],'no-store')
            info=json.load(response)
        self.assertTrue(info['supported'])
        self.assertEqual(info['adapters'][0]['example_prompt'],'toy_face, portrait')
        session.predict.assert_not_called()

    def test_hub_import_requires_same_browser_guard_and_package_capability(self):
        self.start('predict',{'prompt':'fox'},predict=Mock(return_value={}))
        with self.assertRaises(HTTPError) as denied:self.request('/demo/hub/import',{},demo=False)
        self.assertEqual(denied.exception.code,403)
        with self.assertRaises(HTTPError) as unsupported:self.request('/demo/hub/search',{'query':'portrait'})
        self.assertEqual(unsupported.exception.code,400)

    def test_hub_routes_search_and_import_without_inference(self):
        from fxbex.lora_hub import HfLoraLibrary
        from threading import Lock
        session=self.start('predict',{'prompt':'fox'},predict=Mock(return_value={}))
        hub=object.__new__(HfLoraLibrary);hub.search=Mock(return_value=[{'repo':'owner/style'}]);hub.install=Mock(return_value='hf-style')
        session.adapter.lora_hub=hub;session._predict_lock=Lock()
        with self.request('/demo/hub/search',{'query':'style'}) as response:
            self.assertEqual(json.load(response)['results'][0]['repo'],'owner/style')
        payload={'repo':'owner/style','revision':'a'*40,'filename':'style.safetensors'}
        with self.request('/demo/hub/import',payload) as response:self.assertEqual(json.load(response)['id'],'hf-style')
        hub.install.assert_called_once_with(**payload);session.predict.assert_not_called()
