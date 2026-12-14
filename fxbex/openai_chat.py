"""/v1/chat/completions, shared by `fxbx serve` (portal) and server.serve.

Protocol features work with every chat package. Features that change generation (sampling, tools, reasoning effort) are passed to the
adapter only if it lists them in `chat_options`; otherwise the request is rejected rather than silently answered differently."""
import json
import time

MODEL_OPTIONS = ('temperature', 'top_p', 'top_k', 'seed', 'tools', 'reasoning_effort', 'enable_thinking')
# accepted and ignored only at these values, which mean "do nothing"
NOOPS = {'n': (1,), 'presence_penalty': (0,), 'frequency_penalty': (0,), 'logprobs': (False,), 'logit_bias': ({},),
         'response_format': ({'type': 'text'},), 'store': (False, True)}
IGNORED = ('user', 'metadata', 'parallel_tool_calls', 'service_tier', 'safety_identifier', 'prompt_cache_key')
FIELDS = ('model', 'messages', 'max_tokens', 'max_completion_tokens', 'stream', 'stream_options', 'stop', 'tool_choice', 'chat_template_kwargs')


def _text(content):
    """OpenAI allows content as a list of parts; text parts are joined, anything else (images, audio) is not supported"""
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(p, dict) and p.get('type') == 'text' and isinstance(p.get('text'), str) for p in content):
        return ''.join(p['text'] for p in content)
    raise ValueError('Message content must be text')


def parse(data, model):
    if not isinstance(data, dict):
        raise ValueError('Request body must be a JSON object')
    data = dict(data)
    extra = data.pop('chat_template_kwargs', None)
    if isinstance(extra, dict):
        data.update(extra)
    data = {k: v for k, v in data.items() if v is not None and k not in IGNORED}
    for name, allowed in NOOPS.items():
        if name in data:
            if data[name] not in allowed:
                raise ValueError(f'Unsupported value for {name}')
            del data[name]
    unknown = sorted(set(data) - set(FIELDS) - set(MODEL_OPTIONS))
    if unknown:
        raise ValueError('Unsupported request options: ' + ', '.join(unknown))
    if data.get('model', model) != model:
        raise ValueError('Requested model is not loaded')
    messages = data.get('messages')
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        raise ValueError('messages must be a non-empty list of objects')
    messages = [dict(m, content=_text(m.get('content')), role='system' if m.get('role') == 'developer' else m.get('role')) for m in messages]
    if 'max_tokens' in data and 'max_completion_tokens' in data:
        raise ValueError('Specify only one token limit')
    stop = data.get('stop', [])
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(s, str) and s for s in stop):
        raise ValueError('stop must be a string or up to four strings')
    options = {k: data[k] for k in MODEL_OPTIONS if k in data}
    # greedy requests (temperature 0 or omitted) need no adapter support; sampling knobs then have no effect
    if not options.get('temperature'):
        for name in ('temperature', 'top_p', 'top_k', 'seed'):
            options.pop(name, None)
    choice = data.get('tool_choice', 'auto')
    if choice == 'none' or not options.get('tools'):
        options.pop('tools', None)
    elif choice != 'auto':
        raise ValueError('Only tool_choice "auto" or "none" is supported')
    usage = bool((data.get('stream_options') or {}).get('include_usage'))
    return dict(messages=messages, max_new_tokens=data.get('max_completion_tokens', data.get('max_tokens')), options=options,
                stream=bool(data.get('stream')), include_usage=usage, stop=stop)


def _finish(result, stop):
    """-> (assistant message, finish_reason, usage or None) from an adapter result"""
    text, reason = result.get('text', ''), result.get('finish_reason', 'stop')
    cuts = [i for i in (text.find(s) for s in stop) if i >= 0]
    if cuts:
        text, reason = text[:min(cuts)], 'stop'
    message = {'role': 'assistant', 'content': text}
    if result.get('reasoning'):
        message['reasoning_content'] = result['reasoning']
    if result.get('tool_calls'):
        message['tool_calls'] = result['tool_calls']
        message['content'] = text or None
        reason = 'tool_calls'
    metrics = result.get('metrics') or {}
    usage = None
    if type(metrics.get('prompt_tokens')) is int and type(metrics.get('output_tokens')) is int:
        usage = dict(prompt_tokens=metrics['prompt_tokens'], completion_tokens=metrics['output_tokens'],
                     total_tokens=metrics['prompt_tokens'] + metrics['output_tokens'],
                     prompt_tokens_details=dict(cached_tokens=metrics.get('reused_input_tokens', 0)))
    return message, reason, usage


def respond(handler, data, model, chat, on_error):
    """Run one request and write the reply. chat(messages, max_new_tokens, options, on_token) -> adapter result.
    Errors before the first streamed byte propagate to the caller (ordinary 400); later ones are reported inside the stream."""
    request = parse(data, model)
    head = dict(id=f'chatcmpl-{time.time_ns()}', created=int(time.time()), model=model)
    if not request['stream']:
        result = chat(request['messages'], request['max_new_tokens'], request['options'], None)
        message, reason, usage = _finish(result, request['stop'])
        body = dict(head, object='chat.completion', choices=[dict(index=0, message=message, finish_reason=reason)], fxbex=result)
        if usage:
            body['usage'] = usage
        return handler.send(200, body)

    state = dict(started=False, dead=False, sent=set())

    def write(payload):
        if state['dead']:
            return
        # A client that went away must not abort the generation: the worker protocol has to be read to its end.
        try:
            handler.wfile.write(b'data: ' + (payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()) + b'\n\n')
            handler.wfile.flush()
        except OSError:
            state['dead'] = True

    def chunk(delta, reason=None):
        if not state['started']:
            state['started'] = True
            try:
                handler.send_response(200)
                handler.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                handler.send_header('Cache-Control', 'no-store')
                handler.end_headers()
            except OSError:
                state['dead'] = True
            chunk({'role': 'assistant'})
        write(dict(head, object='chat.completion.chunk', choices=[dict(index=0, delta=delta, finish_reason=reason)]))

    def on_token(delta):
        for key in ('reasoning_content', 'content'):
            if delta.get(key):
                state['sent'].add(key)
                chunk({key: delta[key]})

    try:
        # stop strings cut the finished text, so those requests are sent as one piece
        result = chat(request['messages'], request['max_new_tokens'], request['options'], None if request['stop'] else on_token)
    except Exception as exc:
        if not state['started']:
            raise
        write({'error': on_error(exc)})
        return
    message, reason, usage = _finish(result, request['stop'])
    for key in ('reasoning_content', 'content'):       # whatever the adapter did not stream itself
        if message.get(key) and key not in state['sent']:
            chunk({key: message[key]})
    if message.get('tool_calls'):
        chunk({'tool_calls': [dict(call, index=i) for i, call in enumerate(message['tool_calls'])]})
    chunk({}, reason)
    if request['include_usage'] and usage:
        write(dict(head, object='chat.completion.chunk', choices=[], usage=usage))
    write(b'[DONE]')
