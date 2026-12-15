"""Browser interface for an already loaded, serialized local model session."""
import mimetypes
from pathlib import Path
from secrets import token_urlsafe

from .schema import resolve_sample

UPLOAD_LIMIT = 16 * 1024 * 1024
DEMO_BODY_LIMIT = UPLOAD_LIMIT * 4 // 3 + 65536  # one base64 image plus the rest of the form
IMAGE_KINDS = {'image/png': (b'\x89PNG\r\n\x1a\n', '.png'), 'image/jpeg': (b'\xff\xd8\xff', '.jpg'),
               'image/webp': (b'RIFF', '.webp')}


def save_uploads(value, folder):
    """Replace browser uploads {"$upload": "data:image/...;base64,..."} with a saved file path."""
    import base64, binascii
    if isinstance(value, list):
        return [save_uploads(item, folder) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) != {'$upload'}:
        return {key: save_uploads(item, folder) for key, item in value.items()}
    head, _, data = str(value['$upload']).partition(',')
    mime = head.removeprefix('data:').removesuffix(';base64')
    if mime not in IMAGE_KINDS or not head.endswith(';base64') or len(data) > DEMO_BODY_LIMIT:
        raise ValueError('업로드는 PNG, JPEG, WebP 이미지여야 합니다.')
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError('업로드한 이미지를 읽지 못했습니다.') from None
    magic, suffix = IMAGE_KINDS[mime]
    if len(raw) > UPLOAD_LIMIT or not raw.startswith(magic) or (mime == 'image/webp' and raw[8:12] != b'WEBP'):
        raise ValueError('업로드는 16 MiB 이하의 PNG, JPEG, WebP 이미지여야 합니다.')
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (token_urlsafe(18) + suffix)
    path.write_bytes(raw)
    return str(path)


class WebDemo:
    def __init__(self, session):
        self.session = session
        self.images = {}
        contract = session.manifest.get('io_contract') or {}
        method = contract.get('method')
        if method not in ('chat', 'predict'):
            method = 'chat' if callable(getattr(session.adapter, 'chat', None)) else 'predict'
        sample = contract.get('example_input')
        if not isinstance(sample, dict):
            sample = {'messages': [{'role': 'user', 'content': ''}]} if method == 'chat' else {}
        if method=='predict' and (contract.get('inputs',{}).get('output') or {}).get('type')=='path':
            sample={k:v for k,v in sample.items() if k!='output'}
        from .lora import catalog
        self.config = {
            'model': session.manifest['model']['name'],
            'lora': catalog(session.adapter),
            'lora_hub': self.hub() is not None,
            'default_loras':getattr(session,'default_loras',[]),
            'method': method,
            'auto_max_tokens': getattr(session, 'auto_max_tokens', False) is True,
            'inputs': contract.get('inputs') or {},
            'outputs': contract.get('outputs') or {},
            'example': sample,
            'expected_result': contract.get('expected_result'),
        }

    def hub(self):
        from inspect import getattr_static
        from .lora_hub import HfLoraLibrary
        adapter=self.session.adapter
        value=getattr(adapter,'lora_hub',None) if getattr_static(adapter,'lora_hub',None) is not None else None
        return value if isinstance(value,HfLoraLibrary) else None

    def hub_request(self, operation, request):
        hub=self.hub()
        if hub is None:raise ValueError('이 패키지는 Hugging Face LoRA 가져오기를 지원하지 않습니다.')
        if not isinstance(request,dict):raise ValueError('Expected a JSON object')
        if operation=='search':return {'results':hub.search(request.get('query',''))}
        if set(request)!={'repo','revision','filename'}:raise ValueError('Choose repository, revision and weight file')
        with self.session._predict_lock:
            key=hub.install(**request)
        return {'id':key,'lora':self.loras()}

    def loras(self):
        from .lora import catalog
        self.config['lora']=catalog(self.session.adapter)
        return self.config['lora']

    def run(self, request, invoke):
        if not isinstance(request, dict):
            raise ValueError('입력은 JSON 객체여야 합니다.')
        request = save_uploads(request, Path(self.session.report_dir).resolve() / 'demo' / 'uploads')
        inputs = resolve_sample({'example_input': request}, self.session.root, self.session.manifest)
        if self.config['method'] == 'chat':
            # No limit given: a package that picks its own (auto_max_tokens) is not cut at 32, which left reasoning models with an empty answer.
            return {'result': invoke(lambda: self.session.chat(
                inputs['messages'], inputs.get('max_new_tokens')))}
        contract=self.session.manifest.get('io_contract') or {}
        output=(contract.get('inputs') or {}).get('output') or {}
        if output.get('type')=='path':
            root=Path(self.session.report_dir).resolve()/'demo'
            root.mkdir(parents=True,exist_ok=True)
            suffix=Path(str((contract.get('example_input') or {}).get('output',''))).suffix
            inputs['output']=str(root/(token_urlsafe(18)+suffix))
        result = invoke(lambda: self.session.predict(inputs))
        response = {'result': result}
        if isinstance(result, dict) and isinstance(result.get('image_path'), str):
            root = Path(self.session.report_dir).resolve()
            path = Path(result['image_path'])
            if not path.is_absolute():
                path = root / path
            path = path.resolve()
            mime = mimetypes.guess_type(path.name)[0]
            if (path.is_relative_to(root) and path.is_file()
                    and mime in ('image/png', 'image/jpeg', 'image/webp', 'image/svg+xml')
                    and path.stat().st_size <= 32 * 1024 * 1024):
                key = token_urlsafe(18)
                if len(self.images) >= 16:
                    self.images.pop(next(iter(self.images)))
                self.images[key] = (path, mime)
                response['image_url'] = '/demo/image/' + key
                response['image_type'] = mime
        return response

    def image(self, key):
        path, mime = self.images[key]
        root = Path(self.session.report_dir).resolve()
        if path.resolve() != path or not path.is_relative_to(root):
            raise ValueError('Invalid image path')
        with path.open('rb') as stream:
            data = stream.read(32 * 1024 * 1024 + 1)
        if len(data) > 32 * 1024 * 1024:
            raise ValueError('Image exceeds the display size limit')
        return data, mime
