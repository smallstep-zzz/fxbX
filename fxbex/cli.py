"""CLI for local FXB_EX packages; SDK is imported only for runtime operations."""
import argparse
import contextlib
import shutil
import json
import os
import re
from pathlib import Path
import sys
import threading
import time
from zipfile import BadZipFile, ZipFile
from .package import inspect
from .validation import validate
from .hub import PACKAGE_SUFFIXES


def _native_graph_package(path):
    from .native_fxb import PRODUCER_MEMBER

    try:
        with ZipFile(path) as archive:
            members = set(archive.namelist())
            return PRODUCER_MEMBER in members and 'execution_plan.json' not in members
    except (FileNotFoundError, BadZipFile):
        return False


def _run_native_graph_sample(package, output):
    from safetensors.torch import load_file, save_file
    from .checkpoint import SafeTensorWeights
    from .execution_fxb import ExecutionFXB

    sample = Path(package + '.sample.safetensors')
    weights = Path(package + '.weights')
    if not sample.is_file():
        raise ValueError(f'Missing native graph sample: {sample}')
    if output and Path(output).suffix != '.safetensors':
        raise ValueError('Native graph tensor output requires a .safetensors destination')
    with ExecutionFXB(package, weights=SafeTensorWeights(weights) if weights.exists() else None) as model:
        entry = model.plan['entries']['forward']
        tensors = load_file(str(sample))
        if all(name in tensors for name in entry['inputs']):
            inputs = tuple(tensors[name] for name in entry['inputs'])
        elif len(entry['inputs']) == 1 and 'image0' in tensors:
            inputs = (tensors['image0'],)
        else:
            raise ValueError(f'Sample needs tensors named {entry["inputs"]}')
        results = dict(zip(entry['outputs'], model.predict(inputs), strict=True))
    report = {'outputs': {name: {'shape': list(tensor.shape), 'dtype': str(tensor.dtype)}
                          for name, tensor in results.items()}}
    if output:
        save_file({name: tensor.contiguous().clone() for name, tensor in results.items()}, output)
        report['result_file'] = str(Path(output).resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _native_manifest(path):
    from .native_fxb import read_native_manifest
    return read_native_manifest(path)


def _inspect_native(path, manifest, memory):
    from .native_fxb import validate_native
    result = validate_native(path, verify_official=False)
    producer = result.pop('producer_metadata') or {}
    result['model'] = manifest.get('model')
    if 'execution_plan' in producer:
        from .execution_fxb import read_execution_plan, _memory_gate
        plan = read_execution_plan(path)
        result['execution_plan'] = {'schema': plan.get('schema'), 'entries': {
            name: {'inputs': entry['inputs'], 'outputs': entry['outputs'], 'steps': len(entry['steps'])}
            for name, entry in plan['entries'].items()}}
        result['compatibility'] = plan['compatibility']
        if memory:
            result['memory_plan'] = _memory_gate(plan)
    elif 'graph_plan' in producer:
        from .graph_fxb import read_graph_plan
        plan = read_graph_plan(path)
        result['execution_plan'] = plan
        result['compatibility'] = plan['compatibility']
    else:
        result['execution_plan'] = None
        result['compatibility'] = manifest.get('versions')
        result['runtime'] = 'furiosa_llm.LLM(model_dir, fxb=path)'
    result['compatibility_scope'] = 'recorded contract only; current environment and NPU execution not checked'
    return result


def _save_result(result, report_dir, output):
    result['report_dir'] = str(report_dir)
    destination = Path(output).resolve() if output else report_dir / 'result.json'
    kind = destination.suffix.lower()
    if kind in ('.png', '.svg'):
        image = result.get('image_path')
        if not isinstance(image, str):
            raise ValueError(f'{kind[1:].upper()} output requires a model that returns an image')
        source = Path(image).resolve()
        with source.open('rb') as stream:
            is_png = stream.read(8) == b'\x89PNG\r\n\x1a\n'
        if kind == '.png' and not is_png:
            if source.suffix.lower() == '.svg':
                raise ValueError('The model returns an SVG image; save it with -o result.svg')
            raise ValueError('The model did not return a PNG image')
        if kind == '.svg' and (is_png or source.suffix.lower() != '.svg'):
            raise ValueError('The model did not return an SVG image')
        if source != destination:
            shutil.copyfile(source, destination)
        result['image_path'] = str(destination)
        result_path = report_dir / 'result.json'
        image_path = destination
    else:
        result_path = destination
        image_path = None
    result['result_file'] = str(result_path)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return image_path


def _runtime_call(callback, log):
    """Keep framework diagnostics separate from answers and JSON results."""
    if log is None:
        return callback()
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        return callback()


def _load_with_progress(callback, stream, interval=5, label=lambda: 'Model loading'):
    """Report elapsed time without inventing a completion percentage. label() names the stage; None pauses the reports."""
    stopped = threading.Event()
    started = time.monotonic()
    interactive = stream.isatty()
    displayed = False
    def report():
        nonlocal displayed
        while not stopped.wait(interval):
            name = label()
            if name is None:
                continue
            message = f'{name}... {int(time.monotonic() - started)}s elapsed'
            # \033[K clears the rest of the line: a shorter stage name must not leave the tail of a longer one
            print(('\r' if interactive else '') + message + ('\033[K' if interactive else ''),
                  end='' if interactive else '\n', file=stream, flush=True)
            displayed = True
    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    try:
        return callback()
    finally:
        stopped.set()
        thread.join()
        if interactive and displayed:
            print(file=stream, flush=True)


def _chip(value):
    match = re.fullmatch(r'(?:npu[:\- ]?)?(\d+)', value.strip(), re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError('use one NPU number such as 1, npu:1 or NPU-1')
    return int(match[1])


def _main(argv, resources):
    parser = argparse.ArgumentParser(
        prog='fxbx', description='Download, inspect and run compiled model packages.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  fxbx fetch yolo11-onnx
  fxbx inspect model.fxbx
  fxbx validate model.fxbx --integrity-only
  fxbx validate model.fxbx --weights-dir ./weights
  fxbx run model.fxbx --input inputs.json -o result.json
  fxbx chat model.fxbx
  fxbx serve --port 8000
  fxbx serve model.fxbx --port 8000
  fxbx serve model.fxbx --device 1
  fxbx serve Qwen/Qwen4-35B-A3B@ctx96k-0.3 --port 8000   # chat page can install skills from a GitHub repo
  fxbx cache list
  fxbx cache remove org/model
  fxbx doctor

Validation checks static readiness; it does not run inference or prove NPU execution.
Run precompiled packages from a file or the model catalog.""")
    sub = parser.add_subparsers(dest='action', required=True)
    from . import __version__
    parser.add_argument('--version',action='version',version='%(prog)s '+__version__)
    p = sub.add_parser('inspect', help='Verify integrity and display the manifest; no SDK needed')
    p.add_argument('package', help='Path to a .fxbx or legacy .fxbex archive')
    p.add_argument('--memory', action='store_true', help='Show logical memory/lifetime plan without loading the NPU')
    p = sub.add_parser('validate', help='Check integrity, SDK, adapter, weights and device availability without inference')
    p.add_argument('package', help='Path to a .fxbx or legacy .fxbex archive')
    p.add_argument('--integrity-only', action='store_true', help='Verify archive only; skip SDK, weights and device checks')
    p.add_argument('--weights-dir', help='Override the external checkpoint/weights directory')
    for name in ('describe','sample'):
        p=sub.add_parser(name,help='Show I/O contract or example input without running the model')
        p.add_argument('package')
    sub.add_parser('doctor', help='Report installed SDK versions and RNGD device status')
    p = sub.add_parser('ui', help='Open the model catalog and local serving console')
    p.add_argument('--port', type=int, default=7861, help='HTTP port (default: 7861)')
    device = {'type': _chip, 'metavar': 'N', 'help': 'NPU to use, such as 1 or NPU-1; without it a terminal asks, listing idle NPUs from furiosa-smi'}
    p.add_argument('--device', **device)
    for name, help_text in (
        ('run', 'Run JSON inputs or start interactive chat for a chat adapter'),
        ('chat', 'Chat interactively, or process a messages JSON file'),
        ('predict', 'Run a tensor DAG with named JSON inputs'),
        ('serve', 'Serve the loaded package over local HTTP'),
    ):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument('package', nargs='?' if name=='serve' else None, help='Model catalog ID or local .fxbx archive')
        p.add_argument('--verbose',action='store_true',help='Show internal SDK/compiler diagnostics on the terminal')
        p.add_argument('--report-dir', help='Directory for runtime logs and evidence')
        p.add_argument('--device', **device)
        p.add_argument('--weights-dir', help='Override external checkpoint/weights directory')
        p.add_argument('--allow-sdk-mismatch', action='store_true',
                       help='Compatibility flag for older commands; version differences warn by default')
        if name != 'serve':
            p.add_argument('--input', help='JSON file: named tensors for predict, or {"messages": [...]} for chat')
            p.add_argument('-o', '--output', help='Save response JSON, or use a .png or .svg path for a model that returns that image')
            p.add_argument('--max-new-tokens', type=int, default=32, help='Chat token limit (default: 32)')
            if name == 'run':
                p.add_argument('--sample', action='store_true', help='Run the packaged example once, including for chat models')
                p.add_argument('--image', help='Use an image file instead of the packaged image sample')
        else:
            p.add_argument('--port', type=int, default=8000, help='HTTP port (default: 8000)')
            p.add_argument('--lora',action='append',default=[],metavar='ID[=SCALE]',help='Restore a packaged or locally imported LoRA')
    p=sub.add_parser('fetch', help='Download a catalog release into the shared FXBEX cache')
    p.add_argument('package')
    p.add_argument('--refresh', action='store_true', help='Recheck catalog and force a fresh HF download')
    p=sub.add_parser('cache', help='List downloaded models with their disk use, or remove them')
    p.add_argument('operation', choices=['list','remove','clear'])
    p.add_argument('model', nargs='?', help='remove: MODEL or MODEL@VERSION as cache list shows it')
    p.add_argument('--yes', action='store_true', help='Delete without asking')
    p.add_argument('--keep-originals', action='store_true', help='remove: keep original checkpoint files in the HF cache')
    p.add_argument('--json', action='store_true', help='list: machine-readable output')
    p=sub.add_parser('tunnel',help='Connect your browser computer to a remote serving port over SSH')
    p.add_argument('host',help='SSH alias or user@hostname; run this on your browser computer')
    p.add_argument('--local-port',type=int,default=8000)
    p.add_argument('--remote-port',type=int,default=8000)
    p.add_argument('--print-only',action='store_true',help='Print the equivalent SSH command without connecting')
    args=parser.parse_args(argv)
    if args.action in ('run','chat','predict','serve','ui'):
        from . import devices
        requested=args.device if args.device is not None else int(os.environ[devices.ENV]) if os.environ.get(devices.ENV) else None
        chip=devices.choose(requested,devices.npus(),interactive=devices.can_ask())
        # An environment variable crosses into the SDK Python re-run and every worker, so ask only once.
        if chip is not None:os.environ[devices.ENV]=str(chip)
    if args.action=='tunnel':
        from .tunnel import launch
        return launch(args.host,args.local_port,args.remote_port,print_only=args.print_only)
    if args.action in ('ui','serve'):
        from .portal import launch
        from .lora import cli_selection
        initial=getattr(args,'package',None)
        loras=cli_selection(getattr(args,'lora',[]))
        if loras and not initial:raise ValueError('--lora requires an initial model')
        options={k:getattr(args,k) for k in ('weights_dir','report_dir','allow_sdk_mismatch','verbose') if getattr(args,k,None)}
        launch(args.port,initial=initial,loras=loras,load_options=options)
        return 0
    if args.action=='cache':
        from .settings import cache_root
        root=cache_root()/'models'
        files=sorted(p for suffix in PACKAGE_SUFFIXES for p in root.rglob('*'+suffix)) if root.exists() else []
        from . import cache
        if args.operation=='remove':
            if not args.model:raise ValueError('Name the model: fxbx cache remove MODEL[@VERSION]')
            return cache.remove(args.model,yes=args.yes,keep_originals=args.keep_originals,root=root)
        if args.operation=='clear':
            if files:
                _, _, rows = cache.scan(root)
                print(f'{len(rows)} downloaded models in {root} (fxbx cache list shows them; the HF cache is kept)')
                if not cache.confirm('Remove all of them?', args.yes):
                    return 1
            import shutil
            if root.is_symlink():raise ValueError('Refusing to clear a symlinked cache root')
            if root.exists():shutil.rmtree(root)
            print(json.dumps({'cache':str(root),'files':[str(p) for p in files],'cleared':True}))
            return 0
        _, hub, rows = cache.scan(root)
        if args.json:
            print(json.dumps({'cache':str(root),'hf_cache':str(hub),'files':[str(p) for p in files],'models':rows,'cleared':False}))
        else:
            print(cache.table(root, hub, rows))
        return 0
    if args.action=='fetch':
        from .hub import resolve_package
        print(json.dumps({'package':str(resolve_package(args.package,refresh=args.refresh))}))
        return 0
    if args.action in ('run','chat','predict','serve','doctor') or (args.action=='validate' and not args.integrity_only):
        from .settings import runtime_python
        interpreter=runtime_python()
        if Path(interpreter)!=Path(sys.executable):
            import subprocess
            from .sdk_runner import worker_command
            print('Using SDK Python: '+interpreter,file=sys.stderr,flush=True)
            code=subprocess.call(worker_command(interpreter,'fxbx',*(sys.argv[1:] if argv is None else argv)))
            return code if code>=0 else 128-code
    if args.action=='chat' and not args.input:
        print('Welcome to FXBEX Chat!\nModel: '+args.package+
              '\n모델을 준비하고 있습니다. 적재가 완료되면 >>> 뒤에 질문을 입력하세요.'+
              '\n/reset: 대화 초기화 · /quit: 종료 및 모델 해제\n',file=sys.stderr,flush=True)
    if args.action in ('run','chat','predict','serve','describe','sample','inspect','validate'):
        from .hub import resolve_package
        args.package=str(resolve_package(args.package))
    if args.action == 'run' and args.sample and not args.input and not args.image:
        if _native_graph_package(args.package):
            return _run_native_graph_sample(args.package, args.output)
    sample_contract=None
    if args.action=='run' and args.image and args.input:
        raise ValueError('Use --image or --input, not both')
    if args.action=='run' and not args.input:
        from .schema import describe
        sample_contract=describe(args.package)
        if args.image and (sample_contract['method']!='predict' or 'image' not in sample_contract['inputs']):
            raise ValueError('This package does not declare an image input; inspect its input contract')
        if args.image and not Path(args.image).is_file():
            raise ValueError('Image file does not exist')
        if sample_contract['method']=='chat' and not args.sample:
            sample_contract=None
    if args.action == 'inspect' and _native_manifest(args.package) is not None:
        result=_inspect_native(args.package,_native_manifest(args.package),args.memory)
    elif args.action == 'inspect':
        m=inspect(args.package)
        result={'model':m['model'],'runtime':m['runtime'],'compatibility':m['compatibility'],
                'standalone':m['standalone'],'bundled_python':bool(m['runtime'].get('bundled_python')),
                'delivery':m.get('delivery'), 'provenance':m.get('provenance',{'status':'unknown'}), 'files':len(m['files']),
                'artifact_bytes':sum(x['size'] for x in m['files'].values()),'integrity_verified':True}
        for field in ('release_version', 'verified_runtime_support'):
            if field in m:
                result[field] = m[field]
        if args.memory:
            from .memory import inspect_archive, summarize
            result['memory_plan'] = summarize(inspect_archive(args.package))
    elif args.action == 'validate':
        result = validate(args.package, integrity_only=args.integrity_only, weights_dir=args.weights_dir)
    elif args.action in ('describe','sample'):
        from .schema import describe,example_inputs
        result=describe(args.package) if args.action=='describe' else example_inputs(args.package)
    elif args.action=='doctor':
        from .runtime import doctor
        result=doctor()
    else:
        from .runtime import Session
        from .dependencies import MissingPackages, missing_import, offer_install
        # SDK/compiler diagnostics may print; keep JSON results on stdout.
        if args.action == 'predict' and not args.input:
            raise ValueError('--input JSON file is required for tensor prediction')
        progress_stream = sys.stderr
        def report_warning(message):
            print('Warning: '+message, file=progress_stream, flush=True)

        session=Session(args.package,report_dir=args.report_dir,weights_dir=args.weights_dir,
                        allow_sdk_mismatch=args.allow_sdk_mismatch,report_warning=report_warning)
        log_path=session.report_dir/'runtime.log'
        print(f'Loading package; diagnostics: {log_path}',file=sys.stderr,flush=True)
        # SDK loggers may retain the stream from load until worker shutdown.
        log = None if args.verbose else resources.enter_context(log_path.open("a", buffering=1))
        def invoke(callback):
            return _runtime_call(callback, log)
        attempted = set()
        while True:
            try:
                _load_with_progress(lambda: invoke(session.__enter__), progress_stream)
                break
            except (MissingPackages, ModuleNotFoundError) as exc:
                missing = exc if isinstance(exc, MissingPackages) else missing_import(exc)
                if missing is None or attempted.intersection(missing.missing) or not offer_install(missing, progress_stream):
                    raise
                attempted.update(missing.missing)
                from importlib import invalidate_caches
                invalidate_caches()
        try:
            print(f'NPU package ready; reports: {session.report_dir}',file=sys.stderr,flush=True)
            from .execution import memory_text
            print('Memory: '+memory_text(getattr(session,'memory',None)),file=sys.stderr,flush=True)
            if sample_contract is not None:
                from .schema import resolve_sample
                data=resolve_sample(sample_contract,session.root,session.manifest)
                if args.image:
                    data['image']=str(Path(args.image).resolve())
                if sample_contract['method']=='chat':
                    result=invoke(lambda: session.chat(data['messages'],data.get('max_new_tokens',args.max_new_tokens)))
                else:result=invoke(lambda: session.predict(data))
            elif args.action=='predict' or (args.action=='run' and session.manifest['runtime']['adapter']=='runnable_dag'):
                if not args.input:raise ValueError('--input JSON file is required for tensor prediction')
                result=invoke(lambda: session.predict(json.loads(Path(args.input).read_text())))
            elif args.input:
                data=json.loads(Path(args.input).read_text())
                result=invoke(lambda: session.chat(data['messages'],data.get('max_new_tokens',args.max_new_tokens)))
            else:
                messages=[]
                print('모델 적재 완료. 대화를 시작하세요. (/reset: 초기화 · /quit: 종료)',flush=True)
                while True:
                    try:prompt=input('>>> ')
                    except EOFError:break
                    if prompt.strip()=='/quit':break
                    if prompt.strip()=='/reset':messages=[];continue
                    if not prompt.strip():continue
                    candidate=messages+[{'role':'user','content':prompt}]
                    result=invoke(lambda: session.chat(candidate,args.max_new_tokens))
                    messages=candidate+[{'role':'assistant','content':result['text']}]
                    print(result['text'],flush=True)
                return
            if isinstance(result,dict):result.setdefault('memory',getattr(session,'memory',None))
        finally:invoke(lambda: session.__exit__(None,None,None))
        image_path = _save_result(result, session.report_dir, args.output)
        if image_path is not None:
            print(image_path)
            return 0 if result.get('valid', True) else 1
        if not args.verbose:
            # Full raw diagnostics remain in result.json and runtime.log.
            result={key:value for key,value in result.items() if key not in
                    ('memory','compiler_calls','replay_hits','npu_tasks','validated_audit','current_request_traced')}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result.get('valid', True) else 1

def main(argv=None):
    try:
        with contextlib.ExitStack() as resources:
            return _main(argv, resources) or 0
    except Exception as exc:
        from .diagnostics import describe_error
        detail = describe_error(exc)
        print(f'fxbx: {detail["message"]}', file=sys.stderr)
        for key in ('hint', 'url', 'command'):
            if detail.get(key):
                print(detail[key],file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
