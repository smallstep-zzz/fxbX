"""Use SKILL.md folders with a model behind `fxbx serve`.

    fxbx serve MODEL --port 8000
    python -m fxbex.skill_chat --skills DIR   # DIR/<name>/SKILL.md

Tool calls depend on the model adapter, so the model asks for things in plain text:
`LOAD_SKILL: name` and, after a skill is loaded, `RUN: command`.
Every command is shown and runs only if you type y.
"""
import argparse
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

MAX_STEPS = 5
OUTPUT_LIMIT = 4000


def load_skills(root):
    skills = {}
    for path in sorted(Path(root).expanduser().glob('*/SKILL.md')):
        text = path.read_text(encoding='utf-8')
        head, body = {}, text
        match = re.match(r'---\n(.*?)\n---\n(.*)', text, re.S)
        if match:
            # shortcut: single-line `key: value` only, use a YAML parser for folded descriptions
            head = dict(line.split(':', 1) for line in match[1].splitlines() if ':' in line)
            body = match[2]
        name = head.get('name', path.parent.name).strip()
        skills[name] = {'description': head.get('description', '').strip(), 'body': body.strip(), 'dir': path.parent}
    return skills


def system_prompt(skills):
    listing = '\n'.join(f'- {name}: {s["description"]}' for name, s in skills.items())
    return ('You can use skills. Available skills:\n' + listing +
            '\nIf one fits the request, reply with only the line `LOAD_SKILL: name` and wait. '
            'After its instructions arrive, follow them. To run a command they require, '
            'reply with only the line `RUN: command`. Otherwise answer normally.')


def server_chat(url, max_tokens, model=None):
    def chat(messages):
        data = {'messages': messages, 'max_tokens': max_tokens}
        if model:
            data['model'] = model
        body = json.dumps(data).encode()
        request = urllib.request.Request(url.rstrip('/') + '/v1/chat/completions', body,
                                         {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.load(response)['choices'][0]['message']['content']
        except urllib.error.HTTPError as error:
            raise RuntimeError(error.read().decode(errors='replace')) from None
    return chat


def run_command(command, cwd):
    if input(f'Run in {cwd}: {command!r} [y/N] ').strip().lower() != 'y':
        return 'The user refused to run this command.'
    try:
        done = subprocess.run(command, shell=True, cwd=cwd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return 'The command timed out after 60 seconds.'
    return f'exit code {done.returncode}\n{(done.stdout + done.stderr)[-OUTPUT_LIMIT:]}'


def turn(chat, messages, skills, run=run_command):
    """Extend messages until the model gives a normal answer, and return it."""
    loaded = messages[0].setdefault('loaded', [])
    for _ in range(MAX_STEPS):
        reply = chat([{'role': m['role'], 'content': m['content']} for m in messages])
        answer = re.sub(r'<think>.*?</think>', '', reply, flags=re.S).strip()
        messages.append({'role': 'assistant', 'content': answer})
        load = re.fullmatch(r'`?LOAD_SKILL:\s*([\w:.-]+)`?', answer)
        command = re.fullmatch(r'`?RUN:\s*(.+?)`?', answer)
        if load:
            skill = skills.get(load[1])
            if skill:
                loaded.append(skill)
                print(f'[skill: {load[1]}]')
                result = f'Instructions of skill {load[1]}:\n{skill["body"]}\n\nNow handle my request.'
            else:
                result = f'There is no skill named {load[1]}.'
        elif command and loaded:
            result = run(command[1], loaded[-1]['dir'])
        else:
            return answer
        messages.append({'role': 'user', 'content': result})
    return 'Stopped: too many skill steps.'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--skills', default='skills')
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--model', help='model name, for servers that require it in the request')
    args = parser.parse_args()
    skills = load_skills(args.skills)
    if not skills:
        parser.error(f'no */SKILL.md under {args.skills}')
    print('skills:', ', '.join(skills), '(/reset, /quit)')
    chat = server_chat(args.url, args.max_tokens, args.model)
    start = {'role': 'system', 'content': system_prompt(skills)}
    messages = [dict(start)]
    while True:
        try:
            text = input('> ').strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text == '/quit':
            return
        if text == '/reset':
            messages = [dict(start)]
            continue
        if not text:
            continue
        before = len(messages)
        messages.append({'role': 'user', 'content': text})
        try:
            print(turn(chat, messages, skills))
        except (RuntimeError, OSError) as error:
            del messages[before:]
            print('error:', error)


if __name__ == '__main__':
    main()
