"""Standalone subprocess client; closing the worker releases its NPU allocation."""
import atexit
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import weakref
from .settings import runs_path, runtime_python

class WorkerRequestError(RuntimeError):
    def __init__(self,message,*,fatal=False,diagnostic=None):
        super().__init__(message);self.fatal=fatal;self.diagnostic=diagnostic


_services=weakref.WeakSet()


class PackageService:
    def __init__(self,package,*,verbose=False,**load_options):
        if set(load_options)-{'weights_dir','report_dir','allow_sdk_mismatch'}:raise ValueError('Unknown worker load option')
        self.verbose=verbose;self.load_options=load_options
        self.package=str(Path(package).resolve())
        self.lock=threading.RLock()
        self.process=None;self.log=None;self.log_path=None;self.loaded=False
        self.context_limit=512;self._cancelled=threading.Event()
        _services.add(self)

    def stop(self):
        with self.lock:
            if self.process:
                if self.process.poll() is None:
                    self.process.terminate()
                    try:self.process.wait(timeout=15)
                    except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
                for stream in (self.process.stdin,self.process.stdout):
                    if stream:
                        with contextlib.suppress(OSError):stream.close()
                self.process=None
            if self.log:self.log.close();self.log=None
            self.loaded=False

    def cancel(self):
        """Cancel only this owned worker, including the spawn/first-read race."""
        self._cancelled.set()
        process=self.process
        if process is not None and process.poll() is None:process.terminate()

    def _start(self):
        run=runs_path()/f'ui_{time.time_ns()}';run.mkdir(parents=True)
        self.log_path=run/'worker.log';self.log=self.log_path.open('w')
        env=dict(os.environ,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
        worker_python=runtime_python()
        from .sdk_runner import worker_command
        self.process=subprocess.Popen(worker_command(worker_python,'fxbex.worker',self.package),env=env,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None if self.verbose else self.log,text=True,bufsize=1)
        if self._cancelled.is_set():self.process.terminate()

    def _request(self,request,on_progress=None,on_token=None):
        try:
            self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush()
            for line in self.process.stdout:
                if line.startswith('@@FXBEX_PROGRESS@@'):
                    event=json.loads(line[len('@@FXBEX_PROGRESS@@'):])
                    if on_progress:on_progress(event['phase'],event['label'])
                elif line.startswith('@@FXBEX_TOKEN@@'):
                    event=json.loads(line[len('@@FXBEX_TOKEN@@'):])
                    if on_token:on_token(event)
                elif line.startswith('@@FXBEX_RESPONSE@@'):
                    response=json.loads(line[len('@@FXBEX_RESPONSE@@'):])
                    if not response.get('ok'):
                        raise WorkerRequestError(response.get('error','Worker failed'),fatal=response.get('fatal',True),
                                                 diagnostic=response.get('diagnostic'))
                    return response
                else:self.log.write(line);self.log.flush()
            code=self.process.wait()
            from .diagnostics import worker_exit
            detail = worker_exit(code,self.log_path)
            raise WorkerRequestError(detail['message'], fatal=True, diagnostic=detail)
        except (BrokenPipeError, ConnectionResetError) as exc:
            from .diagnostics import worker_exit
            detail = worker_exit(self.process.poll(),self.log_path)
            self.stop()
            raise WorkerRequestError(detail['message'], fatal=True, diagnostic=detail) from exc
        except WorkerRequestError as exc:
            if exc.fatal:self.stop()
            raise
        except BaseException:self.stop();raise

    def load(self,on_progress=None,*,loras=None):
        with self.lock:
            if self._cancelled.is_set():raise RuntimeError('Worker service was cancelled')
            if self.loaded and self.process and self.process.poll() is None:return {'ok':True}
            self.stop()
            try:
                self._start()
                result=self._request({'action':'load','options':self.load_options,'loras':loras or []},on_progress)
                capacity=result.get('context_limit',512)
                if type(capacity) is not int or capacity<1:raise ValueError('Invalid worker context limit')
                self.context_limit=capacity;self.loaded=True
                return result
            except BaseException:self.stop();raise

    def web(self,operation,payload=None):
        with self.lock:
            if not self.loaded:raise RuntimeError('Load a package first')
            return self._request({'action':'web','operation':operation,'payload':payload})['value']

    def chat(self,messages,max_new_tokens=32,on_progress=None,options=None,on_token=None):
        with self.lock:
            if not self.loaded:raise RuntimeError('Load a package first')
            if not isinstance(messages,list) or not 1<=len(messages)<=max(16,self.context_limit) or (max_new_tokens is not None and (type(max_new_tokens) is not int or not 1<=max_new_tokens<=self.context_limit)):
                raise ValueError(f'Bounded text history and 1..{self.context_limit} output tokens required')
            if len(json.dumps(messages).encode())>max(65536,self.context_limit*32):raise ValueError('History exceeds package transport budget')
            return self._request({'action':'chat','messages':messages,'max_new_tokens':max_new_tokens,'options':options or {},'stream':on_token is not None},on_progress,on_token)

    def predict(self,inputs):
        with self.lock:
            if not self.loaded:raise RuntimeError('Load a package first')
            if not isinstance(inputs,dict):raise ValueError('Named inputs must be a dictionary')
            return self._request({'action':'predict','inputs':inputs})

    def generate(self, prompt, max_tokens=16, on_token=None):
        with self.lock:
            if not self.loaded:raise RuntimeError('Load a package first')
            if type(max_tokens) is not int or not 1<=max_tokens<=self.context_limit:
                raise ValueError(f'max_tokens must be 1..{self.context_limit}')
            if not isinstance(prompt,(str,list)) or len(json.dumps(prompt).encode())>max(65536,self.context_limit*32):
                raise ValueError('Expected bounded prompt text or chat messages')
            return self._request({'action':'generate','prompt':prompt,'max_tokens':max_tokens},on_token=on_token)

    def unload(self,on_progress=None):
        with self.lock:
            try:
                if self.process and self.process.poll() is None:return self._request({'action':'unload'},on_progress)
                return {'ok':True}
            finally:self.stop()


def _stop_all():
    for service in list(_services):
        with contextlib.suppress(BaseException):service.stop()

atexit.register(_stop_all)
