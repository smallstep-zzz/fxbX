"""Native FXB transport and explicit execution of FuryNo5-owned tensor plans.

No compiler, model discovery, Python callbacks, chat scheduler or KV allocator is
loaded from a package. State updates are functional tensor outputs committed only
after stream completion. The producer must establish functional kernel inputs:
opaque EDF ABI alone cannot prove absence of in-place writes or storage aliases.
"""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import zipfile

from .compatibility import check_edf_versions
from .devices import device_name
from .graph_fxb import _bytes, _sha, _file_sha, _tensor_matches
from .merged import MERGED_PREFIX, MergedError, embedded_manifest, pruned_kernels
from .native_fxb import (MAX_EXECUTION_PLAN_SIZE, MAX_JSON_SIZE, MAX_PRODUCER_SIZE,
                         PRODUCER_MEMBER, NativeFXBError, _producer_json, validate_native)


def _merged_sdk_matches(recorded,installed):
    """Merged Runnables are serialized by furiosa-torch, which must match exactly.

    furiosa-tcc only compiled them; a patch release (2026.4.1 vs 2026.4.0) is accepted.
    Measured: a Laya group compiled with TCC 2026.4.1 matched the per-step result on 2026.4.0.
    """
    for name,version in recorded.items():
        have=installed(name)
        if have==version:continue
        if name!='furiosa-tcc' or have.split('.')[:2]!=version.split('.')[:2]:return False
    return True


class ExecutionPlanError(NativeFXBError):
    pass


def frozen_buffer_sha256(value):
    """Hash a bounded plain CPU buffer without modifying or casting its values.

    Framing shared with producers: canonical dtype ASCII, newline, compact JSON
    shape ASCII, newline, then contiguous raw CPU tensor bytes (uint8 view).
    This plain-byte contract needs no producer/compiler package at runtime.
    """
    import torch
    if (type(value) is not torch.Tensor or value.device.type!='cpu'
            or value.requires_grad or value.layout!=torch.strided
            or value.is_conj() or value.is_neg()):
        raise ExecutionPlanError('Frozen buffer hashing requires a plain frozen CPU tensor')
    from .memory import tensor_bytes
    shape=list(value.shape);dtype=str(value.dtype).removeprefix('torch.')
    size=tensor_bytes({'shape':shape,'dtype':dtype})
    if size is None or size>64*1024 or len(shape)>16 or any(n<=0 for n in shape):
        raise ExecutionPlanError('Frozen buffer hashing requires supported tensors of at most 64 KiB')
    raw=bytes(value.detach().contiguous().reshape(-1).view(torch.uint8).tolist())
    header=dtype.encode('ascii')+b'\n'+json.dumps(shape,separators=(',',':')).encode('ascii')+b'\n'
    return hashlib.sha256(header+raw).hexdigest()


class RequestState:
    """A session-owned state loan, separate from shared model weights.

    Mirrors the public Rust Cache::lend ownership rule, using the installed
    Torch allocator. It is not a Rust HbmBuffer or a paged-attention engine.
    """
    def __init__(self,owner,tensors):
        self._owner=owner;self._tensors=tensors;self._closed=False;self._borrowed=False
        self.last_timing=None
    def close(self):
        if not self._closed:self._owner.release_state(self)
    def __enter__(self):return self
    def __exit__(self,kind,error,tb):
        try:self.close()
        except BaseException as cleanup:
            if error is not None:raise error.with_traceback(tb) from cleanup
            raise


def _last_uses(entry):
    return {name:index for index,step in enumerate(entry['steps']) for name in step['inputs']}


def _zero_input_outputs(entry):
    # An inputless EDF can return resident compiler constants rather than launch.
    return {name for step in entry['steps'] if not step['inputs'] for name in step['outputs']}


def _check_value_range(value,spec,torch):
    bounds=spec.get('value_range')
    if bounds is None:return
    if value.device.type!='cpu':
        raise ExecutionPlanError('Range-guarded inputs must be CPU tensors; implicit NPU-to-CPU validation is forbidden')
    with torch.no_grad():
        low,high=torch.aminmax(value)
        if low.item()<bounds['min'] or high.item()>=bounds['max_exclusive']:
            raise ExecutionPlanError('Tensor values are outside the declared value_range')


def _entry_input(value, spec, torch, name):
    if spec.get('packed_int64_input'):
        import sys

        original={'shape':spec['shape'][:-1],'stride':[s//2 for s in spec['stride'][:-1]],'dtype':'int64'}
        if (sys.byteorder!='little' or not _tensor_matches(value,original,torch)
                or value.device.type!='cpu' or value.requires_grad):
            raise ExecutionPlanError('Packed int64 input needs an exact contiguous little-endian CPU tensor: '+name)
        return value.view(torch.int32).reshape(spec['shape'])
    index_dtype = spec.get('index_input_dtype')
    logical = dict(spec, dtype=index_dtype) if index_dtype else spec
    if not _tensor_matches(value, logical, torch) or value.requires_grad:
        raise ExecutionPlanError('Entry input metadata mismatch: '+name)
    if index_dtype:
        if value.device.type != 'cpu':
            raise ExecutionPlanError('Checked int64 indices must be CPU tensors')
        with torch.no_grad():
            # Check and cast the same private snapshot in the original width.
            value = value.clone()
            _check_value_range(value, spec, torch)
            return value.to(dtype=torch.int32)
    _check_value_range(value, spec, torch)
    return value


def _memory_gate(plan,*,clone_persistent_outputs=False):
    from .memory import tensor_bytes,check_budget
    specs=plan['tensors'];sizes={n:tensor_bytes(s) for n,s in specs.items()}
    persistent={n for n,s in specs.items() if s['kind'] in ('parameter','buffer','state')}
    persistent.update(n for e in plan['entries'].values() for n in _zero_input_outputs(e))
    # reset keeps the committed states alive until all replacement zeros finish.
    peak=sum(sizes[n] for n in persistent)+sum(sizes[n] for n in persistent if specs[n]['kind']=='state')
    for entry in plan['entries'].values():
        live = persistent | set(entry['inputs'])
        live_bytes = sum(sizes[name] for name in live)
        last = _last_uses(entry)
        retain = persistent | set(entry['outputs']) | set(entry['state_updates'].values())
        peak = max(peak, live_bytes)
        for index, step in enumerate(entry['steps']):
            for name in step['outputs']:
                if name not in live:
                    live.add(name)
                    live_bytes += sizes[name]
            peak = max(peak, live_bytes)
            for name in step['inputs'] + step['outputs']:
                if name in live and name not in retain and last.get(name, index) <= index:
                    live.remove(name)
                    live_bytes -= sizes[name]
        if clone_persistent_outputs:
            from .output_boundaries import allocation_bytes
            exported_aliases = persistent | set(entry['state_updates'].values())
            peak = max(peak, live_bytes + sum(sizes[name] for name in entry['outputs']
                                             if name in exported_aliases)
                       + allocation_bytes(entry.get('return_values',())))
    try:return check_budget(peak,plan.get('memory_policy'))
    except ValueError as exc:raise ExecutionPlanError(str(exc)) from exc


def validate_execution_plan(plan, *, archived=False):
    """Validate transport/dataflow, without deriving model semantics or compiling."""
    raw=_bytes(plan)
    if len(raw)>MAX_EXECUTION_PLAN_SIZE:raise ExecutionPlanError('Execution plan exceeds 64 MiB JSON limit')
    plan=json.loads(raw)
    if not isinstance(plan,dict):raise ExecutionPlanError('Execution plan must be a mapping')
    def fail(message):raise ExecutionPlanError(message)
    def identifier(value):
        return isinstance(value,str) and 0<len(value)<=256 and not any(ord(c)<32 for c in value)
    def digest(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
    def spec(value):
        if not isinstance(value,dict):fail('Tensor spec must be a mapping')
        shape,stride=value.get('shape'),value.get('stride')
        if (not isinstance(shape,list) or not isinstance(stride,list) or len(shape)>16
                or len(shape)!=len(stride) or any(type(n)!=int or not 0<n<2**63 for n in shape)
                or any(type(n)!=int or not 0<=n<2**63 for n in stride)
                or not identifier(value.get('dtype'))):fail('Tensor requires concrete shape/dtype/stride')
        from .memory import tensor_bytes
        if tensor_bytes(value) is None:fail('Unknown tensor dtype')
    from .output_boundaries import SCHEMA as output_schema, is_metadata_only, validate_returns, is_int64_word_layout
    schema=plan.get('schema')
    has_returns = schema == output_schema
    metadata_only = is_metadata_only(plan)
    if schema not in ('tclmachine.execution-plan.v1','tclmachine.execution-plan.v2',
                      'tclmachine.execution-plan.v3',output_schema):
        fail('Unsupported execution plan schema')
    if schema=='tclmachine.execution-plan.v1' and 'frozen_buffer_guards' in plan:
        fail('Frozen buffer guards require execution plan schema v2')
    guards=plan.get('frozen_buffer_guards')
    if (schema=='tclmachine.execution-plan.v2' or 'frozen_buffer_guards' in plan) and (
            not isinstance(guards,list) or not guards):
        fail('Frozen buffer guards must be a nonempty list when declared or required by schema v2')
    if not isinstance(plan.get('source_metadata'),dict) or not identifier(plan['source_metadata'].get('architecture')):
        fail('Actual source architecture is required')
    if plan.get('device_config')!={'fusion':8,'mesh':'single'} or type(plan['device_config']['fusion'])!=int:fail('Only fusion8/Single is qualified')
    compatibility=plan.get('compatibility',{})
    if not isinstance(compatibility,dict):fail('SDK compatibility must be a mapping')
    packages=compatibility.get('packages',compatibility)
    if (not isinstance(packages,dict) or not metadata_only
            and any(not identifier(packages.get(p)) for p in ('torch','furiosa-torch','furiosa-tcc'))):
        fail('Exact SDK package versions are required')
    if not isinstance(plan.get('compiler_identity'),dict) or any(not identifier(plan['compiler_identity'].get(k)) for k in ('version','revision')):
        fail('Compiler version/revision is required')
    tensors,kernels,entries=(plan.get(k) for k in ('tensors','kernels','entries'))
    if (any(not isinstance(v,dict) for v in (tensors,kernels,entries)) or not entries
            or not metadata_only and (not tensors or not kernels)):
        fail('Plan needs tensors, kernels and entries')
    for name,value in tensors.items():
        if not identifier(name):fail('Invalid tensor identifier')
        spec(value);kind=value.get('kind')
        if kind not in ('user_input','parameter','buffer','state','intermediate'):fail('Unsupported tensor kind')
        if metadata_only and kind != 'user_input':fail('Metadata-only plans may reference request inputs only')
        if 'packed_int64_input' in value and (not has_returns or kind!='user_input'
                or value['packed_int64_input'] is not True or not is_int64_word_layout(value)
                or 'index_input_dtype' in value or 'value_range' in value):
            fail('Packed int64 inputs require a dense two-word user tensor in schema v4')
        if kind in ('parameter','buffer') and not identifier(value.get('target')):fail('External state_dict target is required')
        if 'checkpoint_slice' in value:
            bounds=value['checkpoint_slice']
            if (kind not in ('parameter','buffer') or not identifier(value.get('checkpoint_key'))
                    or not isinstance(bounds,list) or len(bounds)!=2 or any(type(b)!=int for b in bounds)
                    or not 0<=bounds[0]<bounds[1] or not value['shape'] or bounds[1]-bounds[0]!=value['shape'][0]):
                fail('checkpoint_slice needs checkpoint_key and [start, stop) rows matching the shape')
        if 'checkpoint_dtype' in value and (kind not in ('parameter','buffer') or value['checkpoint_dtype'] not in ('float32','float16','bfloat16')
                or value['dtype'].removeprefix('torch.') not in ('float32','float16','bfloat16')):
            fail('checkpoint_dtype casts only external floating tensors')
        if 'value_range' in value:
            bounds=value['value_range']
            if (kind not in ('user_input','parameter','buffer') or value['dtype'].removeprefix('torch.')!='int32'
                    or not isinstance(bounds,dict) or set(bounds)!={'min','max_exclusive'}
                    or any(type(bounds[k])!=int for k in ('min','max_exclusive'))
                    or not -(2**31)<=bounds['min']<bounds['max_exclusive']<=2**31):
                fail('value_range requires external int32 tensor and exact signed-i32 min/max_exclusive bounds')
        if 'index_input_dtype' in value and (
                schema not in ('tclmachine.execution-plan.v3',output_schema) or kind != 'user_input'
                or value['index_input_dtype'] != 'int64' or 'value_range' not in value):
            fail('Checked int64 indices require schema v3 and a range-guarded int32 user input')
        if kind=='state' and value.get('initial')!='zeros':fail('Only explicit zero-initialized state is supported')
        if kind=='state':
            stride=[];width=1
            for dimension in reversed(value['shape']):stride.insert(0,width);width*=dimension
            if value['stride']!=stride:fail('Zero state requires contiguous declared strides')
    guard_targets=set();guard_bytes=0
    for guard in guards or []:
        if (not isinstance(guard,dict) or set(guard)!={'target','shape','dtype','sha256'}
                or not identifier(guard.get('target')) or not digest(guard.get('sha256'))
                or not isinstance(guard.get('shape'),list)
                or any(type(n) is not int or n<=0 for n in guard['shape'])):
            fail('Invalid frozen buffer guard')
        target=guard['target']
        if target in guard_targets:fail('Duplicate frozen buffer guard target')
        declared=[s for s in tensors.values() if s.get('target')==target]
        if (not declared or any(s['kind']!='buffer' or guard['shape']!=s['shape']
                or guard['dtype']!=s['dtype'].removeprefix('torch.') for s in declared)):
            fail('Frozen buffer guard must match a declared buffer target/shape/dtype')
        from .memory import tensor_bytes
        size=tensor_bytes(guard)
        if size is None or size>64*1024:fail('Frozen buffer guard exceeds 64 KiB')
        guard_bytes+=size;guard_targets.add(target)
        if guard_bytes>1024*1024:fail('Frozen buffer guards exceed 1 MiB total')
    for index,(name,kernel) in enumerate(kernels.items()):
        if not identifier(name) or not isinstance(kernel,dict):fail('Invalid kernel')
        if not digest(kernel.get('edf_sha256')) or type(kernel.get('expected_num_fusion'))!=int or kernel['expected_num_fusion']!=8:fail('Kernel needs EDF hash/fusion8')
        abi=kernel.get('abi',{})
        if not isinstance(abi,dict) or any(not isinstance(abi.get(k),list) or (k=='outputs' and not abi[k]) or any(not isinstance(x,str) or not x or len(x)>65536 for x in abi[k]) for k in ('inputs','outputs')):
            fail('Kernel exact EDF input/output ABI is required')
        role=kernel.get('execution_kind','npu_compute')
        if role not in ('npu_compute','static_value_preparation') or (role=='static_value_preparation' and abi['inputs']):
            fail('Static value preparation requires a zero-input EDF; other kernels require NPU evidence')
        if archived:
            member=kernel.get('member')
            if member!=f'edfs/kernel-{index:04d}.edf' or 'edf_path' in kernel:
                fail('Archived kernel must use its registered relative member')
        elif not isinstance(kernel.get('edf_path'),str):fail('Producer kernel needs an EDF path')
    signature={};used=set()
    def refs(value,label,unique=False):
        if not isinstance(value,list):fail(label+' must be a tensor-ID list')
        if any(not isinstance(x,str) or x not in tensors for x in value):fail(label+' references unknown tensors')
        if unique and len(value)!=len(set(value)):fail(label+' contains duplicate tensors')
        return value
    for name,entry in entries.items():
        if not identifier(name) or not isinstance(entry,dict):fail('Invalid entry')
        inputs=refs(entry.get('inputs'),'Entry inputs',True)
        if any(tensors[x]['kind']!='user_input' for x in inputs):fail('Entry inputs must be user_input tensors')
        available=set(inputs)|{n for n,s in tensors.items() if s['kind'] in ('parameter','buffer','state')}
        produced=set();steps=entry.get('steps')
        if not isinstance(steps,list) or not steps and not metadata_only:fail('Entry needs ordered kernel steps')
        for step in steps:
            if not isinstance(step,dict) or not identifier(step.get('kernel')) or step['kernel'] not in kernels:fail('Unknown step kernel')
            key=step['kernel'];used.add(key);kernel=kernels[key]
            args=refs(step.get('inputs'),'Step inputs');out=refs(step.get('outputs'),'Step outputs',True)
            if any(x not in available for x in args):fail('Step reads a tensor before it is available')
            if len(args)!=len(kernel['abi']['inputs']) or len(out)!=len(kernel['abi']['outputs']):fail('Step/EDF arity mismatch')
            if any(x in available or tensors[x]['kind']!='intermediate' for x in out):fail('Step outputs cannot alias or overwrite live inputs/state')
            logical=tuple(tuple((k,tuple(tensors[x][k]) if k!='dtype' else tensors[x][k]) for k in ('shape','dtype','stride')) for x in args+out)
            if key in signature and signature[key]!=logical:fail('Kernel reused with different logical tensor contracts')
            signature[key]=logical;available.update(out);produced.update(out)
        outputs=refs(entry.get('outputs'),'Entry outputs',True)
        if (not outputs and not has_returns or any(x not in available for x in outputs)):
            fail('Entry outputs must be available tensors')
        if any('index_input_dtype' in tensors[x] or 'packed_int64_input' in tensors[x] for x in outputs):
            fail('Narrowed or packed input cannot be an entry output')
        if has_returns:
            validate_returns(entry, outputs, tensors, fail)
        elif 'return_values' in entry:
            fail('Return descriptors require execution plan schema v4')
        updates=entry.get('state_updates')
        if not isinstance(updates,dict):fail('Entry needs explicit state_updates mapping')
        if has_returns and (updates or any(tensors[x]['kind']=='state' for x in outputs)):
            fail('Return descriptors require a stateless entry')
        for target,value in updates.items():
            if target not in tensors or tensors[target]['kind']!='state' or not isinstance(value,str) or value not in produced:
                fail('State update must bind a state slot to a produced tensor')
            if any(tensors[target][k]!=tensors[value][k] for k in ('shape','dtype','stride')):
                fail('State update shape/dtype/stride mismatch')
    if used!=set(kernels):fail('Unreferenced kernels are not allowed')
    _memory_gate(plan)
    return plan


def _archive_plan(archive):
    """Read the binding from the same open archive whose EDFs will be loaded."""
    def document(name, limit=MAX_JSON_SIZE, decode=json.loads):
        try:
            if archive.getinfo(name).file_size>limit:raise ExecutionPlanError('Native JSON exceeds size limit')
            return decode(archive.read(name))
        except (KeyError,ValueError,UnicodeError,zipfile.BadZipFile) as exc:
            if isinstance(exc,ExecutionPlanError):raise
            raise ExecutionPlanError('Invalid execution archive document: '+name) from exc
    producer=document(PRODUCER_MEMBER, MAX_PRODUCER_SIZE, _producer_json)
    if not isinstance(producer,dict) or producer.get('producer')!='fxbex':raise ExecutionPlanError('Missing fxbX execution producer')
    plan=validate_execution_plan(producer.get('execution_plan'),archived=True)
    digest=_sha(plan)
    if producer.get('execution_plan_sha256')!=digest:raise ExecutionPlanError('Execution plan hash changed')
    manifest=document('manifest.json')
    expected={name:[{'bucket':{'tokenwise':{'input_size':1}},'file':k['member']}] for name,k in plan['kernels'].items()}
    members=[info.filename for info in archive.infolist()]
    package=((plan['source_metadata'].get('checkpoint') or {}).get('package_tensors') or {}).get('member')
    try:pruned=pruned_kernels(plan,embedded_manifest(archive))
    except MergedError as exc:raise ExecutionPlanError(str(exc)) from exc
    allowed=({'manifest.json',PRODUCER_MEMBER}|{k['member'] for n,k in plan['kernels'].items() if n not in pruned}
             |({package} if isinstance(package,str) else set())|{m for m in members if m.startswith(MERGED_PREFIX)})
    if len(members)!=len(set(members)) or set(members)!=allowed:
        raise ExecutionPlanError('Archive membership differs from execution plan')
    if (not isinstance(manifest,dict) or manifest.get('format_version')!=2
            or manifest.get('model')!={'architecture':plan['source_metadata']['architecture'],'fxbx_execution_fingerprint':digest}
            or manifest.get('parallel_config')!={'tensor_parallel_size':8,'pipeline_parallel_size':1}
            or manifest.get('versions')!={'furiosa_compiler':plan['compiler_identity']} or manifest.get('kernels')!=expected):
        raise ExecutionPlanError('Native manifest differs from execution plan')
    return plan


def _archive_pruned(archive,plan):
    """Kernels whose EDFs the archive omits because embedded merged runnables replay every use."""
    try:return pruned_kernels(plan,embedded_manifest(archive))
    except MergedError as exc:raise ExecutionPlanError(str(exc)) from exc


def _package_tensors(path,source,targets):
    """Derived buffers (rotary frequencies, ids) that a package ships beside its original-checkpoint binding."""
    if not targets:return {}
    record=source.get('package_tensors') or {}
    if set(record.get('targets') or [])!=targets or not isinstance(record.get('member'),str):
        raise ExecutionPlanError('Package tensors do not match the plan')
    from safetensors.torch import load
    with zipfile.ZipFile(path) as archive:
        raw=archive.read(record['member'])
    if hashlib.sha256(raw).hexdigest()!=record.get('sha256'):raise ExecutionPlanError('Package tensors changed')
    values=load(raw)
    if set(values)!=targets:raise ExecutionPlanError('Package tensors do not match the plan')
    return values


def _from_checkpoint(value,spec,torch):
    """Cast a tensor given in the plan's declared original-checkpoint dtype to the plan dtype."""
    stored=spec.get('checkpoint_dtype')
    if stored and isinstance(value,torch.Tensor) and str(value.dtype).removeprefix('torch.')==stored:
        return value.to(getattr(torch,spec['dtype'].removeprefix('torch.')))
    return value


def read_execution_plan(path):
    validate_native(path,verify_official=False)
    with zipfile.ZipFile(path) as archive:
        plan=_archive_plan(archive);pruned=_archive_pruned(archive,plan)
        for name,kernel in plan['kernels'].items():
            if name in pruned:continue
            with archive.open(kernel['member']) as stream:
                h=hashlib.sha256()
                for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
            if h.hexdigest()!=kernel['edf_sha256']:raise ExecutionPlanError('EDF hash changed')
    return plan


def _fold_expands(step,specs):
    """True when running this weight-only step at load would keep MORE bytes resident than its inputs
    (e.g. int8 weight -> bf16 dequant doubles it): such a step stays a per-call step."""
    from .memory import tensor_bytes
    out=[tensor_bytes(specs[n]) for n in step['outputs']];inp=[tensor_bytes(specs[n]) for n in step['inputs']]
    return None not in out+inp and sum(out)>sum(inp)   # unknown sizes keep the old behaviour (fold)


class ExecutionFXB:
    """Exclusive fixed-shape tensor-plan session; state and temporaries stay on NPU."""
    supports_zero_input_kernels=True
    supports_frozen_buffer_guards=True
    supports_checked_int64_indices=True
    supports_output_boundaries=True
    supports_output_writeback=True
    supports_compact_index_outputs=True
    supports_zeroed_output_returns=True
    supports_complex_views=True
    supports_packed_int64_words=True
    supports_index64_views=True
    def __init__(self,path,*,weights=None,device=None,max_request_states=1,load_buffers=2,load_buffer_bytes=256*1024**2,read_threads='auto',qualification=None):
        device=device or device_name()
        if not re.fullmatch(r'furiosa:\d+',device):raise ExecutionPlanError('Only furiosa:N devices are qualified')
        self._qualification_path=qualification;self.qualification=None
        if type(max_request_states)!=int or max_request_states<1:raise ExecutionPlanError('max_request_states must be a positive integer')
        if type(load_buffers) is not int or load_buffers not in (1,2):raise ExecutionPlanError('load_buffers must be 1 or 2')
        if type(load_buffer_bytes) is not int or load_buffer_bytes<1:raise ExecutionPlanError('load_buffer_bytes must be positive')
        if read_threads!='auto' and (type(read_threads) is not int or not 1<=read_threads<=16):raise ExecutionPlanError("read_threads must be 'auto' or 1..16")
        from .checkpoint import SafeTensorWeights
        self.path=Path(path);self.plan=read_execution_plan(path)
        from .output_boundaries import is_metadata_only
        self.metadata_only=is_metadata_only(self.plan)
        if weights is None and isinstance(self.plan['source_metadata'].get('checkpoint'),dict):
            # Like furiosa-llm .fxb: the package names the original HF checkpoint and holds no weight copy.
            from .hub import original_checkpoint
            source=self.plan['source_metadata']['checkpoint']
            external=[s for s in self.plan['tensors'].values() if s['kind'] in ('parameter','buffer')]
            names={s['target']:s.get('checkpoint_key',s['target']) for s in external if not s.get('package_tensor')}
            weights=SafeTensorWeights(original_checkpoint(source),names=names,
                                      extra=_package_tensors(self.path,source,{s['target'] for s in external if s.get('package_tensor')}))
        self.weights=weights if isinstance(weights,SafeTensorWeights) else dict(weights or {})
        self.load_buffers=load_buffers;self.load_buffer_bytes=load_buffer_bytes;self.read_threads=read_threads;self.load_stats={};self._weight_transfers=None
        self.device=device;self.pruned=set();self.programs={};self.resident={};self.states={};self.stack=None;self.failed=False
        self.memory=_memory_gate(self.plan)
        self._memory_modes={'cpu':self.memory}
        self._lock=threading.RLock()
        self._requests=set();self.last_timing=None;self.max_request_states=max_request_states;self._default_ready=False
        from .memory import tensor_bytes
        self._state_bytes=sum(tensor_bytes(t) for t in self.plan['tensors'].values() if t['kind']=='state')
        self._replay_steps = {}
        self._sequences = {}
        self._merged_programs = {}
        self.merged_status = {}
        specs = self.plan['tensors']
        for entry, recipe in self.plan['entries'].items():
            last = _last_uses(recipe)
            retain = set(recipe['outputs']) | set(recipe['state_updates'].values())
            steps = []
            for index, step in enumerate(recipe['steps']):
                release = tuple(dict.fromkeys(
                    name for name in step['inputs'] + step['outputs']
                    if specs[name]['kind'] in ('user_input', 'intermediate')
                    and name not in retain and last.get(name, index) <= index
                ))
                steps.append((step['kernel'], tuple(step['inputs']),
                              tuple((name, specs[name]) for name in step['outputs']), release))
            self._replay_steps[entry] = steps
    def __enter__(self):
        with self._lock:
            if self.stack is not None:raise ExecutionPlanError('Session already open')
            self.stack=ExitStack()
            try:
                self._load()
                self._report_qualification()
            except BaseException as error:
                self._annotate_failure(error)
                try:self.close()
                except BaseException as cleanup:raise error from cleanup
                raise
            return self
    def _report_qualification(self):
        from . import qualification as q
        self.qualification=q.assess_session(self.path,self.plan,self.weights,self._qualification_path)
        q.announce(self.qualification)
    def _annotate_failure(self,error):
        from . import qualification as q
        q.annotate_failure(error,getattr(self,'qualification',None) or self._unloaded_report())
    def _unloaded_report(self):
        # A load that failed before the receipt was compared still gets the verified-platform note.
        from . import qualification as q
        try:return q.assess_session(self.path,self.plan,self.weights,self._qualification_path)
        except Exception:return None
    def _load(self):
        if self.metadata_only:
            import torch
            self.torch=torch
            return
        import torch,furiosa.torch as sdk
        from furiosa.torch.config import set_cpu_fallback,get_cpu_fallback
        packages=self.plan['compatibility'];packages=packages.get('packages',packages)
        check_edf_versions(packages, ExecutionPlanError)
        from .checkpoint import SafeTensorWeights
        streaming=isinstance(self.weights,SafeTensorWeights)
        if streaming:
            targets={}
            for spec in self.plan['tensors'].values():
                if spec['kind'] not in ('parameter','buffer'):continue
                target=spec['target']
                if target in targets and any(targets[target].get(k)!=spec.get(k) for k in ('shape','stride','dtype','value_range')):
                    raise ExecutionPlanError('External target contracts disagree: '+target)
                targets[target]=spec
            try:self.weights.validate(targets)
            except ValueError as exc:raise ExecutionPlanError(str(exc)) from exc
            # Integer range contracts need value checks before device allocation.
            for target,spec in targets.items():
                if 'value_range' in spec:_check_value_range(self.weights[target],spec,torch)
        for name,spec in self.plan['tensors'].items():
            if spec['kind'] in ('parameter','buffer'):
                if streaming:continue
                value=_from_checkpoint(self.weights.get(spec['target']),spec,torch)
                if not _tensor_matches(value,spec,torch) or value.requires_grad:
                    raise ExecutionPlanError('Missing/incompatible frozen external tensor: '+name)
                _check_value_range(value,spec,torch)
        for guard in self.plan.get('frozen_buffer_guards',[]):
            value=self.weights[guard['target']]
            value=_from_checkpoint(value,next(t for t in self.plan['tensors'].values() if t.get('target')==guard['target']),torch)
            if (list(value.shape)!=guard['shape']
                    or str(value.dtype).removeprefix('torch.')!=guard['dtype']
                    or frozen_buffer_sha256(value)!=guard['sha256']):
                raise ExecutionPlanError('Frozen buffer hash mismatch: '+guard['target'])
            del value
        self.torch,self.sdk=torch,sdk
        sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single());runnables={}
        with zipfile.ZipFile(self.path) as archive:
            if _archive_plan(archive)!=self.plan:raise ExecutionPlanError('Execution plan changed after session construction')
            self.pruned=_archive_pruned(archive,self.plan)
            for name,k in self.plan['kernels'].items():
                if name in self.pruned:continue  # replayed by embedded merged runnables only
                raw=archive.read(k['member'])
                if hashlib.sha256(raw).hexdigest()!=k['edf_sha256']:raise ExecutionPlanError('EDF changed before loading')
                program=sdk.ir.Runnable.from_serialized_edf(raw)
                abi={'inputs':[str(x) for x in program.input_dram_shapes],'outputs':[str(x) for x in program.output_dram_shapes]}
                if any(abi[d]!=k['abi'][d] for d in ('inputs','outputs')) or getattr(program,'expected_num_fusion',None)!=8:raise ExecutionPlanError('Official EDF ABI/fusion mismatch')
                runnables[name]=program
        if not callable(getattr(sdk,'current_stream',None)):raise ExecutionPlanError('Public completion API unavailable')
        from .settings import npu_lock
        self.stack.enter_context(npu_lock());set_cpu_fallback(False)
        if get_cpu_fallback():raise ExecutionPlanError('CPU fallback could not be disabled')
        for name,program in runnables.items():self.programs[name]=sdk.Runnable(program).to(self.device)
        from .load_pipeline import WeightTransfers
        from .memory import tensor_bytes
        def record():
            event=sdk.Event(torch.device(self.device));event.record(sdk.current_stream(torch.device(self.device)));return event
        event_record=record if callable(getattr(sdk,'Event',None)) else None
        if self.load_buffers==2 and event_record is not None:
            try:record().synchronize()
            except (TypeError,NotImplementedError):event_record=None
        window=WeightTransfers(upload=lambda value,spec,async_copy:self._upload(value.detach(),spec,non_blocking=async_copy),
                               synchronize=self._sync,record=event_record,
                               slots=self.load_buffers,max_bytes=self.load_buffer_bytes)
        self._weight_transfers=window
        def read(target,spec):
            value=_from_checkpoint(self.weights[target],spec,torch)
            if not _tensor_matches(value,spec,torch) or value.requires_grad:
                raise ExecutionPlanError('External tensor changed after admission: '+target)
            return value
        jobs,first,aliases=[],{},[]
        for name,spec in self.plan['tensors'].items():
            if spec['kind'] not in ('parameter','buffer'):continue
            target=spec['target']
            if target in first:aliases.append((name,first[target]));continue
            first[target]=name
            jobs.append((name,target,spec,self.weights.staging_bytes(target,spec) if streaming else tensor_bytes(spec)))
        from .load_pipeline import Readahead,resolve_read_threads
        threads=resolve_read_threads(self.read_threads,self.weights.paths()) if streaming else 1
        # A worker's tensor can be a lazy mapping of the file; clone() makes the worker do the actual read.
        ahead=Readahead([(t,lambda t=t,s=s:read(t,s).clone(),b) for _,t,s,b in jobs],threads=threads) if threads>1 else None
        try:
            with window:
                for name,target,spec,size in jobs:
                    self.resident[name]=window.transfer((lambda target=target:ahead.take(target)) if ahead else (lambda target=target,spec=spec:read(target,spec)),spec,size)
        finally:
            if ahead:ahead.close()
        for name,source in aliases:self.resident[name]=self.resident[source]
        self.load_stats=dict(window.stats,read_threads=threads)
        self._weight_transfers=None
        self._sync();self.states={};self._default_ready=False;self.failed=False
        self._build_sequences()
    def replace_parameters(self, values, *, max_bytes=2*1024**3):
        """Upload complete parameter inputs without changing EDFs or checkpoint files.

        Requests must serialize updates with execution. A device update failure
        leaves this session failed; unload before using it again.
        """
        with self._lock:
            if self.stack is None or self.failed:raise ExecutionPlanError('Session is not ready')
            if any(r['state_updates'] for r in self.plan['entries'].values()):
                raise ExecutionPlanError('Parameter updates require a stateless plan')
            torch=self.torch;bindings={};total=0
            for target,value in values.items():
                matches=[(n,s) for n,s in self.plan['tensors'].items() if s.get('target')==target]
                if not matches or any(s['kind']!='parameter' or 'checkpoint_slice' in s for _,s in matches):
                    raise ExecutionPlanError('Only complete parameter inputs may be replaced: '+target)
                if any(g['target']==target for g in self.plan.get('frozen_buffer_guards',[])):
                    raise ExecutionPlanError('Cannot replace a compiled constant: '+target)
                if not isinstance(value,torch.Tensor) or value.device.type!='cpu' or value.requires_grad:
                    raise ExecutionPlanError('Replacement parameters must be detached CPU tensors')
                if any(not _tensor_matches(value,s,torch) for _,s in matches) or not torch.isfinite(value).all():
                    raise ExecutionPlanError('Replacement shape/dtype/layout/values differ: '+target)
                total+=value.numel()*value.element_size()
                if total>max_bytes:raise ExecutionPlanError('Parameter update exceeds staging memory budget')
                bindings[target]=(value,matches)
            if not bindings:return
            resident=self.resident;sequences=self._sequences
            try:
                updated=dict(resident)
                for value,matches in bindings.values():
                    uploaded=self._upload(value,matches[0][1])
                    for name,_ in matches:updated[name]=uploaded
                self._sync();self.resident=updated;self._sequences={}
                self._build_sequences();self._sync()
            except BaseException:
                self.resident=resident;self._sequences=sequences;self.failed=True
                raise

    def _build_sequences(self):
        """Replay each stateless entry as one SDK RunnableSequence: one host call per request.

        Python per-step dispatch dominated small-kernel plans (RF-DETR: ~94% of the
        frame was host time). Steps reading only resident tensors run once here and
        their outputs become sequence constants.
        """
        from furiosa.torch._C import module as sdk_module
        from .memory import tensor_bytes,check_budget
        specs=self.plan['tensors']
        for entry,recipe in self.plan['entries'].items():
            names={n for step in recipe['steps'] for n in step['inputs']+step['outputs']}|set(recipe['inputs'])
            if recipe['state_updates'] or any(specs[n]['kind']=='state' for n in names):continue
            # shortcut: assumes the sequence may hold every intermediate at once; keeps the
            # releasing step loop when a configured budget cannot cover that.
            try:check_budget(sum(tensor_bytes(specs[n]) for n in names|set(self.resident)),self.plan.get('memory_policy'))
            except ValueError:continue
            builder=sdk_module._RunnableSequenceBuilder();nodes={};folded={}
            for index,name in enumerate(recipe['inputs']):nodes[name]=builder.placeholder(index)
            def node(name):
                if name not in nodes:nodes[name]=builder.const_tensor(folded[name] if name in folded else self.resident[name])
                return nodes[name]
            # Fold first: a merged group may read a folded tensor that sits inside its span.
            folded_positions=set()
            for position,step in enumerate(recipe['steps']):
                if not all(n in folded or n in self.resident for n in step['inputs']):continue
                if _fold_expands(step,specs):continue
                result=self.programs[step['kernel']](*(folded[n] if n in folded else self.resident[n] for n in step['inputs']))
                result=result if isinstance(result,(tuple,list)) else [result]
                if len(result)!=len(step['outputs']):raise ExecutionPlanError('Kernel output arity mismatch')
                for name,value in zip(step['outputs'],result):
                    if not _tensor_matches(value,specs[name],self.torch) or value.device.type!='furiosa':
                        raise ExecutionPlanError('NPU output metadata mismatch: '+name)
                    folded[name]=value
                folded_positions.add(position)
            merged,covered,reason=self._merged_groups(entry,recipe)
            launches=0
            for position,step in enumerate(recipe['steps']):
                if position in merged:
                    group,program=merged[position];inner=program._inner
                    launch=builder.runnable(inner.binary,inner.weight,inner.stacks,inner._flattened_params,
                                            [node(n) for n in group['inputs']],inner)
                    for index,name in enumerate(group['outputs']):nodes[name]=builder.getitem(launch,index)
                    launches+=1;continue
                if position in covered or position in folded_positions:continue
                inner=self._kernel(step['kernel'])._inner
                launch=builder.runnable(inner.binary,inner.weight,inner.stacks,inner._flattened_params,
                                        [node(n) for n in step['inputs']],inner)
                for index,name in enumerate(step['outputs']):nodes[name]=builder.getitem(launch,index)
                launches+=1
            builder.output([node(n) for n in recipe['outputs']])
            self._sequences[entry]=(builder.build(),folded)
            self.merged_status[entry]={'merged_runnables':reason,'groups':len(merged),'launches':launches,'folded':len(folded)}
        self._sync()
    def _kernel(self,name):
        if name not in self.programs:
            raise ExecutionPlanError(f'Kernel {name} ships only inside merged runnables; this entry needs them')
        return self.programs[name]
    def _merged_groups(self,entry,recipe):
        """Merged runnables: SDK-serialized Runnables, each covering consecutive plan steps.

        They come from the package itself (merged/ members) or, for older releases, from a sidecar
        folder MODEL.fxbx.merged/ beside it. The plan hash, every member hash, each group's dataflow
        and tensor shapes are checked. A furiosa-torch/-tcc version different from the one that
        wrote them is only a warning: the groups are tried, since per-step EDFs come from the same
        compiler and are no safer. If the groups cannot be used and the package omitted EDFs they
        replace, that is an error instead of a silent fallback.
        """
        merged,covered,reason=self._merged_groups_checked(entry,recipe)
        if reason!='used' and not reason.startswith('used'):
            missing={s['kernel'] for s in recipe['steps']}&self.pruned
            if missing:raise ExecutionPlanError(f'Merged runnables unusable ({reason}); the package omits {len(missing)} EDFs they replace')
            if reason!='absent':
                import warnings;warnings.warn(f'fxbx: merged runnables not used for {entry}: {reason}; running per step',stacklevel=2)
        return merged,covered,reason
    def _merged_groups_checked(self,entry,recipe):
        import importlib.metadata as metadata
        from .graph_fxb import _sha
        archive=zipfile.ZipFile(self.path)
        try:
            embedded=embedded_manifest(archive)
            if embedded is not None:
                manifest=embedded;read=lambda member:archive.read(MERGED_PREFIX+member)
            else:
                root=Path(str(self.path)+'.merged')
                if not (root/'manifest.json').is_file():return {},set(),'absent'
                manifest=json.loads((root/'manifest.json').read_text());read=lambda member:(root/member).read_bytes()
            if manifest.get('schema')!='fxbx.merged-runnables.v1' or manifest.get('execution_plan_sha256')!=_sha(self.plan):
                return {},set(),'plan hash differs'
            note='used'
            if not _merged_sdk_matches(manifest['packages'],metadata.version):
                have={k:metadata.version(k) for k in manifest['packages']}
                note=f"used (written by {manifest['packages']}, running {have})"
                import warnings;warnings.warn('fxbx: merged runnables were written by another SDK version; trying them: '+note,stacklevel=3)
            groups=manifest['entries'].get(entry) or []
        except (OSError,ValueError,KeyError,TypeError,AttributeError,MergedError,metadata.PackageNotFoundError) as exc:
            archive.close();return {},set(),f'unreadable manifest: {exc}'
        try:
            steps,specs=recipe['steps'],self.plan['tensors']
            const,folded=set(self.resident),set()
            for position,step in enumerate(steps):
                if all(n in const for n in step['inputs']):const.update(step['outputs']);folded.add(position)
            merged,covered=[],set()
            # Repeated blocks compile to identical Runnables (weights are inputs): deserialize and upload
            # each distinct member once. The last reader of every tensor is precomputed so the dataflow
            # check stays linear in the plan length.
            loaded,last={},{}
            for position,step in enumerate(steps):
                for n in step['inputs']:last[n]=position
            final=set(recipe['outputs'])
            for group in groups:
                span=group.get('steps')
                # Consecutive among live steps: load-time folded steps may sit between them.
                if (not span or span[-1]>=len(steps) or any(p in covered for p in span)
                        or span!=[p for p in range(span[0],span[-1]+1) if p not in folded]):
                    return {},set(),'group is not consecutive live steps'
                produced,inputs=set(),[]
                for p in span:
                    inputs+=[n for n in steps[p]['inputs'] if n not in produced and n not in inputs]
                    produced.update(steps[p]['outputs'])
                later={n for n in produced if last.get(n,-1)>span[-1] or n in final}
                if group['inputs']!=inputs or set(group['outputs'])!=later:return {},set(),'group differs from plan dataflow'
                key=(group['member'],group['sha256'])
                if key not in loaded:
                    raw=read(group['member'])
                    if hashlib.sha256(raw).hexdigest()!=group['sha256']:return {},set(),'member hash changed'
                    try:loaded[key]=self.sdk.Runnable(self.sdk.ir.Runnable.deserialize(raw)).to(self.device)
                    except Exception as exc:return {},set(),f'SDK could not load merged runnable {group["member"]}: {exc}'
                program=loaded[key];inner=program._inner
                if (inner.expected_num_fusion!=8
                        or [list(s.host_sizes) for s in inner.input_dram_shapes]!=[specs[n]['shape'] for n in group['inputs']]
                        or [list(s.host_sizes) for s in inner.output_dram_shapes]!=[specs[n]['shape'] for n in group['outputs']]):
                    return {},set(),'merged runnable ABI differs from plan'
                merged.append((span[0],(group,program)));covered.update(span)
            self._merged_programs[entry]=[program for _,(_,program) in merged]
            return dict(merged),covered,note
        except KeyError as exc:
            return {},set(),f'missing merged member: {exc}'
        finally:
            archive.close()
    def _sync(self):self.sdk.current_stream(self.torch.device(self.device)).synchronize()
    def _upload(self,value,spec,*,non_blocking=False):
        result=value.to(self.device,non_blocking=non_blocking)
        if not _tensor_matches(result,spec,self.torch) or result.device.type!='furiosa':
            raise ExecutionPlanError('Tensor upload did not preserve its NPU contract')
        return result
    def _allocate_states(self):
        states={}
        for name,spec in self.plan['tensors'].items():
            if spec['kind']=='state':
                dtype=getattr(self.torch,spec['dtype'].removeprefix('torch.'),None)
                if dtype is None:raise ExecutionPlanError('Unknown state dtype')
                value=self.torch.zeros(spec['shape'],dtype=dtype)
                if not _tensor_matches(value,spec,self.torch):raise ExecutionPlanError('Zero state needs its declared contiguous layout')
                states[name]=self._upload(value,spec)
        self._sync();return states
    def _reset(self):self.states=self._allocate_states();self._default_ready=True
    def _check_state(self,state):
        if (not isinstance(state,RequestState) or state._owner is not self or state._closed or state not in self._requests):
            raise ExecutionPlanError('Request state belongs to another or closed session')
        if state._borrowed:raise ExecutionPlanError('Request state is already borrowed by a call')
    def _admit_requests(self,count,output_device='cpu',*,default_present=None):
        if output_device not in self._memory_modes:self._memory_modes[output_device]=_memory_gate(self.plan,clone_persistent_outputs=True)
        default_present=self._default_ready if default_present is None else default_present
        result=dict(self._memory_modes[output_device]);result['known_required_bytes']+=max(0,count+int(default_present)-1)*self._state_bytes
        if result['budget_bytes'] is not None and result['known_required_bytes']>result['budget_bytes']:
            raise ExecutionPlanError('Logical memory estimate including request states exceeds configured budget')
        return result
    def new_state(self):
        with self._lock:
            if self.metadata_only:
                raise ExecutionPlanError('Metadata-only packages have no NPU request state')
            self._healthy()
            if not self._state_bytes:raise ExecutionPlanError('Plan has no state slots')
            if len(self._requests)>=self.max_request_states:raise ExecutionPlanError('Request state limit reached; release an existing request')
            memory=self._admit_requests(len(self._requests)+1)
            try:state=RequestState(self,self._allocate_states())
            except BaseException:self.failed=True;raise
            self._requests.add(state);self.memory=memory;return state
    def release_state(self,state):
        with self._lock:
            self._check_state(state)
            try:self._sync()
            except BaseException:self.failed=True;raise
            state._tensors.clear();state._closed=True
            self._requests.remove(state);self.memory=self._admit_requests(len(self._requests))
    def reset(self,*,state=None):
        with self._lock:
            self._healthy()
            if state is not None:self._check_state(state)
            if self.metadata_only:return
            self._admit_requests(len(self._requests),default_present=self._default_ready or state is None)
            try:
                if state is None:self._reset()
                else:state._tensors=self._allocate_states()
            except BaseException:self.failed=True;raise
    def _healthy(self):
        if self.stack is None or (not self.programs and not self.metadata_only) or self.failed:
            raise ExecutionPlanError('Session must be loaded and healthy')
    def predict(self,inputs=(),*,output_device='cpu',state=None):
        return self.run('forward',inputs,output_device=output_device,state=state)
    def run(self,entry,inputs=(),*,output_device='cpu',state=None):
        try:return self._run(entry,inputs,output_device=output_device,state=state)
        except Exception as error:
            from . import qualification as q
            report=getattr(self,'qualification',None)
            q.annotate_failure(error,report)
            note=q.scope_notice(report,entry,output_device)
            if note:q.add_note(error,note)
            raise
    def _run(self,entry,inputs=(),*,output_device='cpu',state=None):
        queued=time.perf_counter()
        with self._lock:
            wait_s=time.perf_counter()-queued;started=time.perf_counter()
            self._healthy()
            if not isinstance(entry,str) or entry not in self.plan['entries'] or output_device not in ('cpu','furiosa'):raise ExecutionPlanError('Unknown entry/output device')
            if state is not None:self._check_state(state)
            self.memory=self._admit_requests(len(self._requests),output_device,default_present=self._default_ready or state is None)
            recipe=self.plan['entries'][entry]
            return_values=recipe.get('return_values')
            writeback=next((r for r in return_values or () if r['kind']=='writeback'),None)
            if (output_device!='cpu'
                    and any(r['kind'] in ('index64','index64_view','writeback','compact_indices','complex_view','packed_int64')
                            for r in return_values or ())):
                raise ExecutionPlanError('Converted tensor and writeback outputs require CPU return')
            if isinstance(inputs,dict):
                if set(inputs)!=set(recipe['inputs']):raise ExecutionPlanError('Entry input names differ')
                values=inputs
            elif isinstance(inputs,(list,tuple)) and len(inputs)==len(recipe['inputs']):values=dict(zip(recipe['inputs'],inputs))
            else:raise ExecutionPlanError('Entry input arity mismatch')
            values={name:_entry_input(value,self.plan['tensors'][name],self.torch,name)
                    for name,value in values.items()}
            from .output_boundaries import assemble_returns
            if writeback is not None:
                name=writeback['target'];target=values[name]
                if target.device.type!='cpu' or target.requires_grad or not target.is_contiguous():
                    raise ExecutionPlanError('Writeback requires a contiguous CPU buffer without gradients')
                storage=target.untyped_storage().data_ptr()
                for other,value in values.items():
                    if (other!=name and value.device.type=='cpu' and value.numel()
                            and value.untyped_storage().data_ptr()==storage and value is not target):
                        raise ExecutionPlanError('Writeback refuses overlapping storage in distinct inputs')
            if self.metadata_only:
                if output_device!='cpu':
                    raise ExecutionPlanError('Metadata-only packages currently return CPU values')
                bases={name:values[name].cpu() for name in recipe['outputs']}
                return assemble_returns(return_values,bases,self.torch,'cpu')
            if state is not None:state._borrowed=True
            try:
                with self.torch.no_grad():
                    if state is None and not self._default_ready:self._reset()
                    active=self.states if state is None else state._tensors
                    tensors={**self.resident,**active,**{k:self._upload(v,self.plan['tensors'][k]) for k,v in values.items()}}
                    trace_steps = os.environ.get('FXBX_TRACE_STEPS') == '1'
                    if trace_steps:
                        from furiosa.torch.profiler import RecordFunction
                    # Per-step spans need the step loop; everything else replays the prepared sequence.
                    sequence = None if trace_steps else self._sequences.get(entry)
                    folded = {}
                    if sequence is not None:
                        program, folded = sequence
                        result = program.run([tensors[name] for name in recipe['inputs']])
                        if len(result) != len(recipe['outputs']):raise ExecutionPlanError('Sequence output arity mismatch')
                        for name, value in zip(recipe['outputs'], result):
                            if not _tensor_matches(value,self.plan['tensors'][name],self.torch) or value.device.type!='furiosa':
                                raise ExecutionPlanError('NPU output metadata mismatch: '+name)
                            tensors[name] = value
                        del result
                    steps = () if sequence is not None else self._replay_steps[entry]
                    for index, (kernel, input_names, outputs, release) in enumerate(steps):
                        args = tuple(tensors[name] for name in input_names)
                        if trace_steps:
                            with RecordFunction(f'execution_plan::{entry}::{index}::{kernel}', propagate=True):
                                result = self._kernel(kernel)(*args)
                        else:
                            result = self._kernel(kernel)(*args)
                        del args
                        if not isinstance(result,(tuple,list)):result=[result]
                        if len(result)!=len(outputs):raise ExecutionPlanError('Kernel output arity mismatch')
                        for (name, spec), value in zip(outputs, result):
                            if (not _tensor_matches(value,spec,self.torch)
                                    or value.device.type!='furiosa'):
                                raise ExecutionPlanError(f"NPU output metadata mismatch: {name}; "
                                                         f"expected={spec}; got shape={value.shape}, "
                                                         f"dtype={value.dtype}, stride={value.stride()}, device={value.device}")
                            tensors[name]=value
                        del result,value
                        for name in release:
                            tensors.pop(name, None)
                    # CPU copies already own their storage; only NPU outputs need alias protection.
                    persistent_outputs=(set(self.resident)|set(active)|set(recipe['state_updates'].values())|_zero_input_outputs(recipe)|set(folded)
                                        if output_device=='furiosa' else set())
                    output=tuple(tensors[n].cpu() if output_device=='cpu' else
                                 tensors[n].clone() if n in persistent_outputs else tensors[n]
                                 for n in recipe['outputs'])
                    if writeback is not None:self._sync()
                    if return_values is not None:
                        bases=dict(zip(recipe['outputs'],output))
                        if output_device=='cpu':
                            bases.update({n:values[n] for n in bases.keys() & values.keys()
                                          if values[n].device.type=='cpu'})
                        output=assemble_returns(return_values,bases,self.torch,
                                                'cpu' if output_device=='cpu' else self.device,inputs=values)
                    if writeback is None:self._sync()
                    committed={**active,**{slot:tensors[value] for slot,value in recipe['state_updates'].items()}}
                    if state is None:self.states=committed
                    else:state._tensors=committed
                    self.last_timing={'entry':entry,'queue_wait_s':wait_s,'request_s':time.perf_counter()-started,'scope':'completed host request; queue wait excluded'}
                    if state is not None:state.last_timing=dict(self.last_timing)
                    return output
            except BaseException:self.failed=True;raise
            finally:
                if state is not None:state._borrowed=False
    def close(self):
        with self._lock:
            try:
                if self.programs or self._weight_transfers is not None:self._sync()
                if self._weight_transfers is not None:
                    self._weight_transfers.pending.clear();self._weight_transfers.current=None;self._weight_transfers=None
            finally:
                for state in self._requests:state._tensors.clear();state._closed=True
                self._requests.clear()
                self._sequences.clear();self._merged_programs.clear();self.programs.clear();self.resident.clear();self.states.clear();self._default_ready=False
                if self.stack is not None:self.stack.close();self.stack=None
    def __exit__(self,kind,error,tb):
        try:self.close()
        except BaseException as cleanup:
            if error is not None:raise error.with_traceback(tb) from cleanup
            raise
