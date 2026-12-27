"""Makes a ready-made llama.cpp package usable for this project.

    python tools/prepare_library.py <folder with llama.dll and ggml-hip.dll> <output folder>

Writes into the output folder:
- MANIFEST.json: SHA-256 of the libraries. The engine compares them at every start.
- llama.lib, ggml.lib, ggml-base.lib: import libraries for building the engine. Packages do not contain them,
  so they are made here from the names that the DLLs export.

Run it in an "x64 Native Tools Command Prompt for VS 2022" (it uses dumpbin and lib).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

CHECKED = ('llama.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-hip.dll')
LINKED = ('llama.dll', 'ggml.dll', 'ggml-base.dll')
EXPORT = re.compile(r'^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(\S+)')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def run(*command: str) -> str:
    done = subprocess.run(command, capture_output=True, text=True, errors='replace')
    if done.returncode:
        raise SystemExit('%s failed:\n%s' % (command[0], (done.stdout + done.stderr)[-1500:]))
    return done.stdout


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    package, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    missing = [n for n in CHECKED if not (package / n).is_file()]
    if missing:
        raise SystemExit('not in %s: %s' % (package, ', '.join(missing)))
    for tool in ('dumpbin', 'lib'):
        if not shutil.which(tool):
            raise SystemExit('%s was not found: run this in an "x64 Native Tools Command Prompt for VS 2022"' % tool)
    out.mkdir(parents=True, exist_ok=True)
    files = [dict(name=n, bytes=(package / n).stat().st_size, sha256=sha256(package / n)) for n in CHECKED]
    (out / 'MANIFEST.json').write_text(json.dumps(dict(files=files), indent=1), 'utf-8')
    for name in LINKED:
        found = (EXPORT.match(line) for line in run('dumpbin', '/nologo', '/exports', str(package / name)).splitlines())
        names = [m.group(1) for m in found if m]
        if not names:
            raise SystemExit('no exported names found in ' + name)
        stem = name[:-4]
        definition = out / (stem + '.def')
        definition.write_text('LIBRARY %s\nEXPORTS\n%s\n' % (name, '\n'.join('    ' + n for n in names)), 'ascii')
        run('lib', '/nologo', '/machine:x64', '/def:%s' % definition, '/out:%s' % (out / (stem + '.lib')))
        definition.unlink()
        (out / (stem + '.exp')).unlink(missing_ok=True)
        print('%s: %d names' % (stem + '.lib', len(names)))
    print('MANIFEST.json: %d libraries' % len(files))
    return 0


if __name__ == '__main__':
    sys.exit(main())
