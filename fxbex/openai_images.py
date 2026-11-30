"""OpenAI-style POST /v1/images/generations on top of a package's predict()."""
import base64
from pathlib import Path
import re
import time

MAX_N = 4  # 한 요청의 최대 장수: 단일 NPU 서버를 오래 점유하지 않기 위한 상한
SUPPORTED = {'model', 'prompt', 'n', 'size', 'response_format', 'seed', 'steps'}


def generate(request, config, predict):
    """config: 로드된 모델의 web config(model/method/example). predict(inputs) -> dict."""
    if not isinstance(request, dict):raise ValueError('Expected a JSON object')
    unsupported = sorted(set(request) - SUPPORTED)
    if unsupported:raise ValueError('Unsupported request options: ' + ', '.join(unsupported))
    if request.get('model', config['model']) != config['model']:raise ValueError('Requested model is not loaded')
    if request.get('response_format', 'b64_json') != 'b64_json':raise ValueError('Only response_format=b64_json is supported')
    example = config.get('example') or {}
    if config.get('method') != 'predict' or 'prompt' not in example:
        raise ValueError('This model does not generate images from a prompt; use /predict or /v1/chat/completions')
    prompt = request.get('prompt')
    if not isinstance(prompt, str) or not prompt:raise ValueError('prompt is required')
    n = request.get('n', 1)
    if type(n) is not int or not 1 <= n <= MAX_N:raise ValueError(f'n must be an integer from 1 to {MAX_N}')
    seed = request.get('seed')
    if seed is not None and type(seed) is not int:raise ValueError('seed must be an integer')
    inputs = {'prompt': prompt}
    if 'steps' in request:inputs['steps'] = request['steps']
    if 'size' in request:
        match = re.fullmatch(r'(\d+)x(\d+)', str(request['size']))
        if not match:raise ValueError('size must look like 512x512')
        width, height = int(match[1]), int(match[2])
        if 'width' in example and 'height' in example:inputs.update(width=width, height=height)
        elif 'size' in example and width == height:inputs['size'] = width
        else:raise ValueError('This model does not accept that size; omit size to use its default')
    data = []
    for index in range(n):
        item = dict(inputs)
        if seed is not None:item['seed'] = seed + index
        result = predict(item)
        path = result.get('image_path') if isinstance(result, dict) else None
        if not isinstance(path, str):raise ValueError('The model did not return an image')
        data.append({'b64_json': base64.b64encode(Path(path).read_bytes()).decode()})
    return {'created': int(time.time()), 'data': data}
