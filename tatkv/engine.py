"""Starts the engine (mini_engine) and talks to it through its standard input and output."""
from __future__ import annotations

import collections
import ctypes
import json
import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

WINDOWS = os.name == 'nt'


class EngineError(RuntimeError):
    pass


def proc_number(file: str, name: str) -> int:
    """One number of a file in /proc (Linux), such as `MemAvailable:  123 kB`."""
    return int(re.search(r'^%s:\s*(\d+)' % name, Path(file).read_text('ascii'), re.M).group(1))


def free_ram_gib() -> float:
    if not WINDOWS:
        return proc_number('/proc/meminfo', 'MemAvailable') / 2 ** 20

    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ('total', 'free', 'page_total', 'page_free', 'virtual_total', 'virtual_free', 'extended')]
    s = Status()
    s.length = ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise ctypes.WinError()
    return s.free / 2 ** 30


def environment_of(config: dict) -> Dict[str, str]:
    """The environment for the programs that load llama.cpp: the switches of the config file, and the folders of the libraries first where the system looks for them."""
    env = dict(os.environ)
    env.update(config.get('environment', {}))                  # switches of a patched llama.cpp
    search = 'PATH' if WINDOWS else 'LD_LIBRARY_PATH'
    env[search] = os.pathsep.join(str(x) for x in [config['library_dir'], *config.get('extra_path', []), env.get(search, '')] if x)
    return env


class Engine:
    """One running engine. Use it in a `with` block: leaving the block ends the program."""

    def __init__(self, config: dict, arguments: Sequence[str], log: Path, stdin: bool) -> None:
        library = Path(config['library_dir'])
        self._log_path = log
        self._log = open(log, 'wb')
        self._last = collections.deque(maxlen=12)
        command = [config['engine'], '--model', config['model'], '--dll-dir', str(library), '--manifest', config['manifest'],
                   '--device', config['device'], '--ngl', str(config['gpu_layers'])] + [str(a) for a in arguments]
        # An own process group: Ctrl+C stops the front end, which then closes the engine in an orderly way.
        group = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if WINDOWS else dict(start_new_session=True)
        self.process = subprocess.Popen(command, cwd=library, env=environment_of(config), stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=self._log, **group)
        self._ready = False

    def __enter__(self) -> 'Engine':
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ---------------------------------------------------------------- lines from the engine
    def lines(self):
        """Every line the engine prints, until it ends."""
        for raw in self.process.stdout:
            line = raw.decode('utf-8', 'replace').rstrip('\r\n')
            self._last.append(line)
            yield line

    def _until(self, *tags: str, on_text: Optional[Callable[[str], None]] = None) -> Tuple[str, str]:
        for line in self.lines():
            if line.startswith('@@TOK ') and on_text:
                on_text(json.loads(line[6:])['t'])
            for tag in tags:
                if line.startswith(tag):
                    return tag, line[len(tag):].strip()
        raise EngineError(self.failure())

    def failure(self) -> str:
        code = self.process.wait()
        self._log.flush()
        tail = Path(self._log_path).read_text('utf-8', 'replace').strip().splitlines()[-4:]
        hint = '\ndrafting failed (NextN/MTP head): --draft 0 asks without it' if any(x.startswith('ERROR') and 'MTP_' in x for x in tail) else ''
        return 'the engine ended (code %s)\n%s\nlog: %s%s' % (code, '\n'.join(tail), self._log_path, hint)

    def written_bytes(self) -> int:
        """Bytes the engine has written to disk so far (the page file has its full size from the start)."""
        if not WINDOWS:
            try:
                return proc_number('/proc/%d/io' % self.process.pid, 'wchar')
            except (OSError, AttributeError):    # the engine has ended, or this system does not count
                return 0
        counters = (ctypes.c_ulonglong * 6)()
        ok = ctypes.windll.kernel32.GetProcessIoCounters(ctypes.c_void_p(int(self.process._handle)), ctypes.byref(counters))
        return counters[4] if ok else 0

    # ---------------------------------------------------------------- questions
    def wait_ready(self) -> None:
        if not self._ready:
            self._until('@@READY')
            self._ready = True

    def _send(self, line: str) -> None:
        self.process.stdin.write(line.encode('ascii') + b'\n')
        self.process.stdin.flush()

    def tokenize(self, text: str) -> List[int]:
        self.wait_ready()
        self._send('tok\t' + text.encode('utf-8').hex())
        tag, rest = self._until('@@IDS', '@@ERR')
        if tag == '@@ERR':
            raise EngineError(json.loads(rest)['error'])
        return json.loads(rest)

    def ask(self, name: str, prompt: Sequence[int], pages: str, max_new: int, on_text: Callable[[str], None] = lambda s: None,
            seed: int = 1, temperature: float = 0.0, top_p: float = 1.0, squeeze: bool = False) -> Dict:
        """Asks one question. `pages` stay visible while the answer is written. Returns the engine's record of the answer."""
        self.wait_ready()
        row = [name, ','.join(map(str, prompt)), '-', pages, str(max_new), str(seed), '%g' % temperature, '%g' % top_p, 'none', '0']
        self._ready = False
        self._send('\t'.join(row + (['1'] if squeeze else [])))
        tag, rest = self._until('@@ANS', '@@ERR', on_text=on_text)
        if tag == '@@ERR':
            self._ready = True                   # a refused line does not start a question
            raise EngineError(json.loads(rest)['error'])
        return json.loads(rest)

    def close(self) -> int:
        if self.process.poll() is None and self.process.stdin:
            try:
                self._send('quit')
                self.process.stdin.close()
            except OSError:
                pass
        timer = threading.Timer(120, self.process.kill)
        timer.start()
        try:
            for _ in self.lines():               # an engine that still prints must not block on a full pipe
                pass
            code = self.process.wait()
        finally:
            timer.cancel()
            self._log.close()
        return code


def tokenize_file(config: dict, path: Path) -> List[int]:
    """Token ids of a UTF-8 text file (llama-tokenize from the same build). Text that looks like a control token or an escape sequence (\\n) stays as it is."""
    tool = Path(config['library_dir']) / ('llama-tokenize.exe' if WINDOWS else 'llama-tokenize')
    done = subprocess.run([str(tool), '-m', config['model'], '-f', str(path), '--ids', '--no-bos', '--no-escape', '--no-parse-special', '--log-disable'],
                          cwd=tool.parent, env=environment_of(config), stdin=subprocess.DEVNULL, capture_output=True)
    found = re.search(rb'\[([0-9,\s]*)\]', done.stdout)
    if done.returncode or not found:
        raise EngineError('llama-tokenize failed (code %d): %s' % (done.returncode, done.stderr.decode('utf-8', 'replace')[-400:]))
    return [int(x) for x in found.group(1).split(b',') if x.strip()]
