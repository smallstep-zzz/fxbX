# fxbX

Furiosa RNGD에서 배포된 모델을 내려받고 실행하는 Linux CLI와 Python 라이브러리입니다. [FuryAwesome](https://github.com/smallstep-zzz/furyawesome)에서 실행할 모델과 모델별 예제를 찾을 수 있습니다.

## 설치하고 실행하기

호환 Furiosa SDK와 RNGD 드라이버가 설치된 Linux에서 실행합니다. fxbX는 Python 3.10–3.14를 지원하며, 모델마다 검증된 SDK와 Python 의존성이 다를 수 있습니다.

```bash
python -m pip install fxbx --upgrade --no-cache-dir
fxbx run yolo11-onnx --sample
fxbx chat Qwen3.5-9B-FP8-dynamic
```

### 채팅 모델 서빙과 스킬

채팅 모델을 서빙하면 브라우저 화면에서 **스킬**(`SKILL.md`)을 설치해 쓸 수 있습니다. GitHub 저장소 주소만 넣으면 됩니다. 자세한 사용법은 [스킬 쓰기](#스킬-쓰기)를 보세요.

```bash
python -m pip install --upgrade fxbx
fxbx serve Qwen/Qwen4-35B-A3B@ctx96k-0.3 --port 8000
```

`http://127.0.0.1:8000/`을 열고(원격 서버라면 SSH 터널 사용) 스킬 란에 `https://github.com/danielwh2/sprite-stacking` 같은 주소를 넣거나, 프롬프트에 주소를 그대로 보내세요.

모델명으로 실행하면 카탈로그에서 릴리스를 찾아 파일을 내려받고 공유 캐시를 재사용합니다. `org/model@release`로 버전을 지정할 수 있습니다. 로컬 `.fxbx`와 기존 `.fxbex` 파일도 열 수 있습니다. 채팅은 `/reset`으로 초기화하고 `/quit`으로 종료합니다. 채팅 모델을 한 번만 실행하려면 `fxbx run MODEL --sample`을 사용합니다.

```bash
fxbx --help
fxbx doctor
fxbx fetch MODEL --refresh
fxbx cache list
fxbx cache remove MODEL@VERSION
fxbx cache clear
```

`fxbx cache list`는 받은 모델을 표로 보여 줍니다. PACKAGE는 패키지와 부속 파일, ORIGINAL은 패키지가 첫 실행에 받는 원본 체크포인트 파일(HF 캐시)이고, 하드링크로 같은 파일은 한 번만 셉니다. `--json`은 기계용 출력입니다. `fxbx cache remove`는 모델 하나를 지우며 HF 캐시의 패키지와, 다른 받은 모델이 쓰지 않는 원본 파일도 함께 지웁니다(`--keep-originals`로 원본 유지). 지울 목록을 보여 주고 `[y/N]`으로 확인을 받으며, `--yes`를 붙이면 묻지 않고 지웁니다(스크립트용). 물을 터미널이 없는데 `--yes`도 없으면 지우지 않습니다. `fxbx cache clear`는 fxbX 캐시의 모델 파일만 모두 지웁니다. 다운로드한 파일을 실행할 때는 신뢰할 수 있는 배포자의 모델만 사용하세요. 일부 패키지에는 로드할 때 실행하는 Python 어댑터가 포함됩니다.

## 로컬 모델 확인과 실행

```bash
fxbx inspect model.fxbx
fxbx validate model.fxbx --integrity-only
fxbx describe model.fxbx
fxbx sample model.fxbx
fxbx run model.fxbx --input inputs.json -o result.json
```

`inspect`에서 무결성, 런타임 설정, 원본 모델 정보와 논리 메모리 계획(`--memory`)을 확인할 수 있습니다. `validate`는 SDK, 어댑터와 가중치 등 실행 조건을 검사합니다. `--integrity-only`는 SDK나 NPU 없이 파일만 검사할 수 있으며, 어느 쪽도 추론을 실행하지 않습니다. 외부 가중치가 필요한 모델에는 `--weights-dir`로 체크포인트 경로를 지정합니다.

입력 및 결과 형식은 모델의 계약을 따릅니다. 샘플이 포함된 모델에는 `--sample`, 이미지 입력이 선언된 모델에는 `--image photo.jpg`를 사용할 수 있습니다. 이미지 생성 결과는 `fxbx run FLUX.2-klein-4B --sample -o image.png`처럼 저장합니다.

NPU가 여러 장인 서버에서는 `run`·`chat`·`predict`·`serve`·`ui`에 `--device 3`(또는 `NPU-3`)을 붙여 사용할 칩을 지정합니다. 지정하지 않고 터미널에서 실행하면 `furiosa-smi status`의 NPU 목록이 나오고, 사용 중인 NPU는 회색으로 보이며 고를 수 없습니다. ↑↓와 Enter로 고르거나 NPU 번호 키(예: `3`)를 누르면 바로 선택됩니다. 비어 있는 NPU가 하나뿐이면 묻지 않고 그 NPU를 씁니다. 지정한 NPU가 없거나 사용 중이면 지금 쓸 수 있는 NPU와 `--device` 값을 알려 줍니다. 환경변수 `FXBX_NPU=3`도 같은 뜻입니다. 이 화면과 안내 문구는 기본이 영어이며, 로케일이 한국어(`LANG=ko_KR.UTF-8`)이거나 `FXBX_LANG=ko`이면 한국어로 나옵니다. 다른 언어는 `fxbex/i18n.py`의 `CATALOGS`에 번역을 추가하면 됩니다. 패키지에 포함된 코드가 첫 번째 칩(`furiosa:0`)으로 고정된 모델은 다른 NPU를 고르면 오류로 알려 줍니다.

## Python과 HTTP

```python
from fxbx import LLM

with LLM("chat.fxbx") as model:
    print(model.generate("안녕하세요"))
```

이미지 감지에는 `YOLO(path).predict(image)`, 이미지 생성에는 `ImageGeneration(path).generate(prompt)`, 일반 모델에는 `Model(path).predict(inputs)`를 사용합니다. 텐서 계약이 선언된 Runnable DAG는 `as_torch(path)`로 추론용 PyTorch 모듈처럼 호출할 수 있습니다. 공식 Furiosa LLM을 쓰는 프로그램에는 [hug 어댑터 예제](examples/hug_llm.py)를 참고하세요.

```bash
fxbx serve --port 8000
```

모델을 지정하면 바로 적재합니다. 예를 들어 Qwen4 채팅 모델은 다음과 같이 서빙합니다.

```bash
fxbx serve Qwen/Qwen4-35B-A3B@ctx96k-0.3 --port 8000
```

채팅은 `http://127.0.0.1:8000/v1/chat/completions`에서 OpenAI 호환 요청(스트리밍, `usage`, `stop`; 샘플링·도구 호출·`reasoning_effort`는 지원하는 어댑터에서만)을, 이미지 생성 모델은 `/v1/images/generations`에서 OpenAI 호환 요청(`prompt`, `n`≤4, `size`, `seed`·`steps` 확장)을 받아 `b64_json`으로 돌려줍니다. 예측 모델은 `/predict`에서 JSON 입력을 받습니다. 지원하는 생성 옵션은 모델과 어댑터에 따라 달라집니다.

### 스킬 쓰기

채팅 모델을 서빙하면 브라우저 화면(`http://127.0.0.1:8000/`)의 **스킬**에서 `SKILL.md`를 설치해 쓸 수 있습니다.

- GitHub 저장소 주소(`https://github.com/danielwh2/sprite-stacking`)만 넣고 **스킬 설치**를 누르면 저장소의 `SKILL.md`를 모두 찾습니다. 하나면 바로, 여러 개면 목록에서 골라 설치합니다. `…/tree/main/skills`처럼 폴더 주소나 `…/blob/…/SKILL.md` 주소, `SKILL.md` 내용 붙여넣기도 됩니다.
- 프롬프트에 저장소 주소만 보내거나 `이 스킬 설치해줘 https://github.com/…`라고 써도 같게 동작합니다. 설치 전에 내용을 보여 주고 확인을 받습니다.
- 체크한 스킬의 지침이 질문과 함께 모델에 전달됩니다. 스킬 폴더의 `scripts`·`references` 같은 다른 파일은 가져오지 않습니다. 스킬은 그 브라우저에만 저장되며, 이 화면은 명령을 실행하지 않습니다. 긴 스킬은 답이 나오기 시작할 때까지 오래 걸립니다.
- 채팅 답은 생성되는 대로 화면에 이어서 보입니다.

명령까지 실행해야 하는 스킬은 터미널에서 씁니다. 모델이 고른 스킬의 지침을 불러오고, 명령은 보여 준 뒤 `y`를 입력해야 실행합니다. 예시는 [examples/skills](examples/skills)에 있습니다.

```bash
python -m fxbex.skill_chat --url http://127.0.0.1:8000 --skills examples/skills
```

### 브라우저 화면과 SSH 터널

`fxbx serve`로 모델을 적재하면 `http://127.0.0.1:PORT/`에서 브라우저 실행 화면을 열 수 있습니다. 화면은 패키지의 입력 예제를 불러오고, 채팅 답변·생성 이미지·의사결정 결과를 표시합니다. 예제 입력은 [examples/web](examples/web)에 있습니다.

![fxbx serve 브라우저 화면: sdxl-turbo를 서빙 중인 모델 콘솔](https://raw.githubusercontent.com/smallstep-zzz/fxbX/main/docs/images/serve-console.png)

원격 NPU 서버라면 내 컴퓨터에서 포트를 포워딩한 뒤 브라우저에서 같은 주소를 엽니다. `SERVER`는 실제 SSH 호스트나 별칭으로 바꿉니다.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8081:127.0.0.1:8081 SERVER
```

`fxbx serve --port 8000`은 FuryAwesome의 모델 카탈로그를 엽니다. 카테고리에서 모델을 고르고 **서빙 시작**을 누르면, 같은 화면에서 샘플을 실행하고 호출 코드를 복사할 수 있습니다. `fxbx serve MODEL`은 해당 모델을 자동으로 적재합니다. 자세한 내용은 [모델 서빙 콘솔](docs/MODEL_CONSOLE.md)을 확인하세요.

기본은 LoRA 없이 바로 실행합니다. 지원 패키지의 웹 화면에서 **LoRA 추가 옵션**을 펼치면 목록·강도·추천 프롬프트를 선택할 수 있습니다. Hub 가져오기를 지원하는 패키지는 Hugging Face 검색과 다운로드·가중치 호환 검사도 제공합니다. 미지원 패키지에는 이 옵션을 표시하지 않습니다. 자세한 범위는 [LoRA 사용 안내](docs/LORA.md)를 확인하세요.

네이티브 실행 계획의 가중치 로딩은 SDK 완료 이벤트로 보호하는 두 버퍼 전송을 사용합니다. 대기열 제한·직렬 비교 옵션·계측 범위는 [가중치 로딩 안내](docs/WEIGHT_LOADING.md)를 확인하세요.

이미지 생성 응답의 `image_path`는 서버의 파일 경로입니다. 첫 요청에는 런타임 준비 시간이 더해질 수 있습니다.

## 재사용 가능한 Gradio 모델 페이지

기본 `fxbx serve`와 `fxbx ui`는 위 모델 서빙 콘솔을 엽니다. Gradio로 별도의 커스텀 화면을 만들려면 Gradio를 설치하고 [examples/model_page.py](examples/model_page.py)를 복사하고 `PACKAGE`에 기존 모델 파일 경로를 지정하세요. 페이지에서 모델을 적재·해제하고 실행 시간을 확인할 수 있습니다.

## SDK 환경과 파일 형식

NPU 실행에는 대상 모델에 맞는 Furiosa SDK와 PyTorch가 필요합니다. 먼저 `fxbx doctor`를 실행하세요. fxbX는 누락된 패키지의 설치를 제안할 수 있습니다. 시스템 드라이버는 호스트에서 설치해야 합니다. 다른 Python 환경에 호환 SDK가 설치되어 있다면 `FXBEX_WORKER_PYTHON`에 해당 Python 실행 파일의 경로를 지정할 수 있습니다.

SDK Python을 별도로 지정해도 실행 코드는 현재 CLI의 fxbX 버전을 사용합니다. SDK 환경에 남은 구버전 fxbX로 전환하지 않으며, 그 환경의 Torch·Furiosa SDK와 의존성을 사용합니다. CLI를 갱신하려면 활성 환경에서 `python -m pip install --upgrade fxbx`를 실행하세요.

`.fxbx`와 구형 `.fxbex`는 fxbX 모델 패키지입니다. 공식 `.fxb`는 해당 Furiosa 런타임에서 사용합니다. fxbX는 지원되는 그래프 FXB를 위한 `GraphFXB`와 커스텀 실행 계획을 위한 `ExecutionFXB`도 제공합니다. 일부 파일은 [외부 체크포인트](docs/CHECKPOINT_WEIGHTS.md)가 필요합니다.
