import base64,io,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from fxbex.openai_images import generate
from fxbex.server import serve

PNG=b'\x89PNGfake'
FLUX={'model':'m','method':'predict','example':{'prompt':'x','width':512,'height':512,'steps':4}}
SQUARE={'model':'m','method':'predict','example':{'prompt':'x','size':512}}
CHAT={'model':'m','method':'chat','example':{'messages':[]}}


class Images(unittest.TestCase):
    def setUp(self):
        self.path=Path(tempfile.mkdtemp())/'a.png';self.path.write_bytes(PNG)
        self.predict=Mock(side_effect=lambda inputs:{'image_path':str(self.path)})

    def test_maps_openai_fields_to_predict_inputs(self):
        out=generate({'prompt':'fox','n':2,'size':'256x384','seed':10,'steps':4},FLUX,self.predict)
        self.assertEqual([base64.b64decode(i['b64_json']) for i in out['data']],[PNG,PNG])
        self.assertEqual([c.args[0] for c in self.predict.call_args_list],[
            {'prompt':'fox','width':256,'height':384,'steps':4,'seed':10},
            {'prompt':'fox','width':256,'height':384,'steps':4,'seed':11}])

    def test_square_size_models(self):
        generate({'prompt':'fox','size':'1024x1024'},SQUARE,self.predict)
        self.assertEqual(self.predict.call_args.args[0],{'prompt':'fox','size':1024})
        with self.assertRaises(ValueError):generate({'prompt':'fox','size':'512x256'},SQUARE,self.predict)

    def test_rejects_bad_requests_before_running_the_model(self):
        for request,config in [({},FLUX),({'prompt':'x','n':9},FLUX),({'prompt':'x','size':'big'},FLUX),
                ({'prompt':'x','response_format':'url'},FLUX),({'prompt':'x','quality':'hd'},FLUX),
                ({'prompt':'x','model':'other'},FLUX),({'prompt':'x','seed':'1'},FLUX),({'prompt':'x'},CHAT)]:
            with self.assertRaises(ValueError,msg=request):generate(request,config,self.predict)
        self.predict.assert_not_called()

    def test_server_route(self):
        session=SimpleNamespace(adapter=SimpleNamespace(runtime=SimpleNamespace(capacity=512)),
            manifest={'model':{'name':'m'},'io_contract':{'method':'predict','example_input':FLUX['example']}},memory=None,predict=self.predict)
        with patch('fxbex.server.HTTPServer') as server,patch('builtins.print'):
            serve(session,8000)
        body=json.dumps({'prompt':'fox'}).encode();responses=[]
        server.call_args.args[1].do_POST(SimpleNamespace(headers={'Content-Length':str(len(body))},rfile=io.BytesIO(body),
            path='/v1/images/generations',send=lambda code,result:responses.append((code,result))))
        self.assertEqual(responses[0][0],200);self.assertEqual(len(responses[0][1]['data']),1)


if __name__=='__main__':unittest.main()
