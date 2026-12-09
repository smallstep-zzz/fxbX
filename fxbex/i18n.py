"""User-facing text: English is the source language; other languages translate it by exact text.

Pick a language with FXBX_LANG (e.g. ko), else the first of LC_ALL, LC_MESSAGES, LANG.
To add a language, add a dict to CATALOGS; text without a translation stays English.
"""
import os

CATALOGS = {
    'ko': {
        'Choose an NPU  (↑↓ move · number key picks directly · Enter confirm · q cancel)':
            '사용할 NPU를 고르세요  (↑↓ 이동 · 숫자 키로 바로 선택 · Enter 확인 · q 취소)',
        'in use ({load})': '사용 중 ({load})',
        'available': '사용 가능',
        'NPU-{key}: no such NPU.': 'NPU-{key}: 없는 번호예요.',
        '{label}: in use, cannot be selected.': '{label}: 사용 중이라 고를 수 없어요.',
        'NPU-{chip} not found. Visible NPUs: {ids}': 'NPU-{chip}를 찾을 수 없습니다. 보이는 NPU: {ids}',
        '(none)': '없음',
        'To run on another NPU, add {options}.': '다른 NPU에서 실행하려면 {options}를 붙이세요.',
        'This package hard-codes the first chip (furiosa:0), so NPU-{chip} cannot be used. '
        'Run without --device, or use a republished package.':
            '이 패키지는 NPU 번호가 첫 번째 칩(furiosa:0)으로 고정되어 있어 NPU-{chip}를 쓸 수 없습니다. '
            '--device 없이 실행하거나, 다시 게시된 패키지를 사용하세요.',
        'All NPUs are busy right now. Try again when a job finishes (fxbx doctor shows the status).':
            '지금은 모두 사용 중입니다. 작업이 끝난 뒤 다시 시도하세요. (fxbx doctor로 상태를 볼 수 있습니다)',
        'Available NPUs: {items}': '사용할 수 있는 NPU: {items}',
        'Could not read the NPU list, so NPU-{n} cannot be checked. Run furiosa-smi status.':
            'NPU 목록을 읽지 못해 NPU-{n}를 확인할 수 없습니다. furiosa-smi status를 확인하세요.',
        'NPU-{n}: no such NPU. Visible NPUs: {ids}': 'NPU-{n}: 없는 NPU입니다. 보이는 NPU: {ids}',
        'NPU-{n}: in use (utilization {load}). {hint}': 'NPU-{n}: 사용 중입니다 (사용률 {load}). {hint}',
        'Only {label} is idle, so it is used.': '비어 있는 NPU가 {label} 하나라서 이 NPU를 사용합니다.',
        'Selected: {label}. Next time, pass --device {n} to skip this prompt.':
            '선택: {label}. 다음부터는 --device {n}으로 바로 지정할 수 있어요.',
        'The default NPU ({label}) is in use. {hint}': '기본 NPU({label})가 사용 중입니다. {hint}',
        'Another job is using the NPU.': '다른 작업이 NPU를 사용 중입니다.',
        'Stop serving on the other fxbX console or wait for the NPU job to finish, then retry.':
            '다른 fxbX 콘솔에서 서빙을 중지하거나 기존 NPU 작업이 끝난 뒤 다시 시도하세요.',
    },
}


def language():
    explicit = os.environ.get('FXBX_LANG')
    if explicit:
        return explicit.lower()[:2]
    for name in ('LC_ALL', 'LC_MESSAGES', 'LANG'):
        if os.environ.get(name):
            return os.environ[name].lower()[:2]
    return 'en'


def t(text, **fields):
    return CATALOGS.get(language(), {}).get(text, text).format(**fields)
