import io,json,unittest
from types import SimpleNamespace
from unittest.mock import patch
from fxbex.server import serve
from fxbex.openai_chat import parse

class Chat(unittest.TestCase):
    def post(self,body,result=None,tokens=(),auto=False,wfile=None):
        calls=[]
        def chat(messages,max_new_tokens,**extra):
            calls.append((messages,max_new_tokens,extra))
            for t in tokens:extra['on_token'](t)
            return dict(result or {'text':'hello stop here','metrics':{'prompt_tokens':3,'output_tokens':2}})
        session=SimpleNamespace(adapter=SimpleNamespace(runtime=SimpleNamespace(capacity=512)),manifest={'model':{'name':'m'}},memory=None,chat=chat,auto_max_tokens=auto)
        with patch('fxbex.server.HTTPServer') as server,patch('builtins.print'):
            serve(session,8000)
        raw=json.dumps(body).encode();sent=[];out=wfile or io.BytesIO()
        request=SimpleNamespace(headers={'Content-Length':str(len(raw))},rfile=io.BytesIO(raw),path='/v1/chat/completions',wfile=out,
            send=lambda code,value:sent.append((code,value)),send_response=lambda c:None,send_header=lambda *a:None,end_headers=lambda:None)
        server.call_args.args[1].do_POST(request)
        return sent,calls,out

    def events(self,out):
        return [e[6:] for e in out.getvalue().decode().split('\n\n') if e]

    def test_plain_request_with_parts_developer_role_and_usage(self):
        sent,calls,_=self.post({'messages':[{'role':'developer','content':[{'type':'text','text':'a'},{'type':'text','text':'b'}]}],'stop':'stop','temperature':0,'top_p':1,'user':'x'})
        code,body=sent[0];self.assertEqual(code,200)
        self.assertEqual(calls[0],([{'role':'system','content':'ab'}],32,{}))
        self.assertEqual(body['choices'][0]['message']['content'],'hello ')
        self.assertEqual(body['usage']['total_tokens'],5)

    def test_auto_limit_and_model_options_reach_the_package(self):
        _,calls,_=self.post({'messages':[{'role':'user','content':'x'}],'temperature':0.7,'chat_template_kwargs':{'enable_thinking':False}},auto=True)
        self.assertEqual(calls[0][1:],(None,{'options':{'temperature':0.7,'enable_thinking':False}}))

    def test_stream_incremental_and_finish_reason(self):
        sent,_,out=self.post({'messages':[{'role':'user','content':'x'}],'stream':True,'stream_options':{'include_usage':True}},
            result={'text':'ab','reasoning':'r','finish_reason':'length','metrics':{'prompt_tokens':1,'output_tokens':3}},
            tokens=[{'reasoning_content':'r'},{'content':'a'},{'content':'b'}])
        events=self.events(out);self.assertEqual(sent,[]);self.assertEqual(events[-1],'[DONE]')
        chunks=[json.loads(e) for e in events[:-1]]
        deltas=[c['choices'][0]['delta'] for c in chunks if c['choices']]
        self.assertEqual(''.join(d.get('content','') for d in deltas),'ab')
        self.assertEqual(''.join(d.get('reasoning_content','') for d in deltas),'r')
        self.assertEqual(chunks[-2]['choices'][0]['finish_reason'],'length')
        self.assertEqual(chunks[-1]['usage']['completion_tokens'],3)

    def test_stream_without_package_support_sends_one_piece(self):
        _,_,out=self.post({'messages':[{'role':'user','content':'x'}],'stream':True})
        self.assertIn('hello stop here',self.events(out)[1])

    def test_disconnected_client_does_not_abort_generation(self):
        class Gone(io.BytesIO):
            def write(self,data):raise BrokenPipeError
        sent,calls,_=self.post({'messages':[{'role':'user','content':'x'}],'stream':True},tokens=[{'content':'a'}],wfile=Gone())
        self.assertEqual((sent,len(calls)),([],1))

    def test_session_gates_options_by_package_support(self):
        from fxbex.runtime import Session
        seen=[]
        adapter=SimpleNamespace(chat=lambda m,n,**o:seen.append((n,sorted(o))) or {},chat_options=('temperature','on_token','auto_max_tokens'))
        session=SimpleNamespace(adapter=adapter,auto_max_tokens=True,_call=lambda op,f:f())
        Session.chat(session,[],None,options={'temperature':1},on_token=print)
        with self.assertRaises(ValueError):Session.chat(session,[],None,options={'tools':[1]})
        plain=SimpleNamespace(adapter=SimpleNamespace(chat=lambda m,n,**o:seen.append((n,sorted(o))) or {}),auto_max_tokens=False,_call=lambda op,f:f())
        Session.chat(plain,[],None,on_token=print)
        self.assertEqual(seen,[(None,['on_token','temperature']),(32,[])])

    def test_rejections(self):
        for bad in ({'n':2},{'logprobs':True},{'functions':[]},{'model':'other'},{'max_tokens':1,'max_completion_tokens':1},
                    {'tools':[{'type':'function'}],'tool_choice':'required'},{'messages':[{'role':'user','content':[{'type':'image_url'}]}]}):
            with self.assertRaises(ValueError,msg=bad):parse({'messages':[{'role':'user','content':'x'}],**bad},'m')

if __name__=='__main__':unittest.main()
