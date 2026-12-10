"""M76 shadow input construction and hash-first notebook source redirect."""
import ast
import base64
import hashlib
import json
import os
from pathlib import Path

ORIGINAL = '/kaggle/input'
SHADOW = '/kaggle/working/m76_input'
K0_SHA = '2a0cb5f621e46dd060d3035f8468166cdb4212d104abbf83d0dc7610511e83c3'


def make_shadow(original, shadow, replacements):
    """Mirror real directories and link leaf files, applying explicit overrides."""
    original, shadow = Path(original), Path(shadow)
    overrides = {}
    for rel, target in replacements.items():
        rel, target = Path(rel), Path(target)
        if rel.is_absolute() or '..' in rel.parts or rel == Path('.'):
            raise ValueError(f'Unsafe override path: {rel}')
        if not (original/rel).is_file() or not target.is_file():
            raise FileNotFoundError(f'Override must identify two readable files: {rel}, {target}')
        with target.open('rb') as stream:
            stream.read(1)
        overrides[rel] = target.resolve(strict=True)
    shadow.mkdir(parents=True,exist_ok=False)
    for directory, dirs, files in os.walk(original, followlinks=True):
        current = Path(directory)
        rel_dir = current.relative_to(original)
        for name in dirs:
            (shadow/rel_dir/name).mkdir(parents=True,exist_ok=True)
        for name in files:
            rel = rel_dir/name
            target = overrides.get(rel, current/name)
            (shadow/rel).symlink_to(target.absolute())
    linked_dirs = [p for p in shadow.rglob('*') if p.is_symlink() and p.is_dir()]
    if linked_dirs:
        raise ValueError(f'Directory symlinks in M76 mirror: {linked_dirs[:5]}')
    for rel, target in overrides.items():
        if (shadow/rel).resolve(strict=True)!=target:
            raise ValueError(f'Shadow override was not retained: {rel}')
    return shadow


def redirect_text(text, filename, shadow=SHADOW):
    """Redirect explicit runtime paths and reject uncompiled source."""
    if ORIGINAL in shadow or not shadow.startswith('/'):
        raise ValueError('Expected absolute isolated shadow root')
    redirected = text.replace(ORIGINAL,shadow)
    compile(redirected, filename, 'exec')
    if ORIGINAL in redirected:
        raise ValueError(f'Unredirected input path in {filename}')
    return redirected


def redirect_frozen(encoded, shadow=SHADOW):
    """Verify the original encoded bytes before changing a decoded execution copy."""
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    if digest!=K0_SHA:
        raise ValueError(f'Unexpected frozen K0 hash: {digest}')
    notebook = json.loads(base64.b64decode(encoded,validate=True))
    for i,cell in enumerate(notebook['cells']):
        if cell.get('cell_type')=='code':
            text=''.join(cell['source'])
            cell['source']=redirect_text(text, f'<K0 frozen cell {i}>',shadow)
    return notebook


def verify_discovery(shadow, expected):
    """Check the same pathlib search mode the unmodified frozen worker invokes."""
    shadow = Path(shadow)
    for basename, target in expected.items():
        target = Path(target).resolve(strict=True)
        hits = {p.resolve(strict=True) for p in shadow.rglob(basename) if p.is_file()}
        if target not in hits:
            raise FileNotFoundError(
                f'{basename} is not discoverable under {shadow}: {target}; '
                'required file link is absent or points to the wrong asset')


def redirect_embedded(text, filename, shadow=SHADOW):
    """Redirect Python workers stored as literal Base64 or gzip/Base64 payloads."""
    import binascii
    import gzip

    source = redirect_text(text, filename, shadow)
    tree = ast.parse(source)
    lines = source.encode('utf8').splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1]+len(line))
    changes = []
    root = ORIGINAL.encode()
    for node in ast.walk(tree):
        if not isinstance(node,ast.Constant) or not isinstance(node.value,str) or len(node.value)<80 or not node.value.isascii():
            continue
        try:
            decoded = base64.b64decode(node.value,validate=True)
            zipped = decoded.startswith(b'\x1f\x8b')
            raw = gzip.decompress(decoded) if zipped else decoded
            if root not in raw:
                continue
            worker = raw.decode('utf8')
            patched = redirect_embedded(worker, filename+':embedded',shadow).encode()
        except (binascii.Error, UnicodeError):
            continue
        replacement = base64.b64encode(gzip.compress(patched,mtime=0) if zipped else patched)
        start=offsets[node.lineno-1]+node.col_offset
        end=offsets[node.end_lineno-1]+node.end_col_offset
        changes.append((start,end,repr(replacement.decode()).encode()))
    output=source.encode('utf8')
    for start,end,replacement in sorted(changes,reverse=True):
        output=output[:start]+replacement+output[end:]
    result=output.decode('utf8')
    compile(result,filename,'exec')
    return result
