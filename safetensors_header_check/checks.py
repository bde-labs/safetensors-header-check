"""Validate a length prefix and header against the reader's rules."""
import json
import struct
from dataclasses import dataclass, field
from typing import Dict, List
from safetensors_header_check import header_json

MAX_HEADER = 100_000_000
MAX = 2**64 - 1
BITS: Dict[str, int] = {
    'BOOL': 8, 'F4': 4, 'F6_E2M3': 6, 'F6_E3M2': 6, 'U8': 8, 'I8': 8,
    'F8_E5M2': 8, 'F8_E4M3': 8, 'F8_E8M0': 8, 'F8_E4M3FNUZ': 8, 'F8_E5M2FNUZ': 8,
    'I16': 16, 'U16': 16, 'F16': 16, 'BF16': 16, 'I32': 32, 'U32': 32, 'F32': 32,
    'C64': 64, 'F64': 64, 'I64': 64, 'U64': 64,
}


@dataclass
class Finding:
    check_id: str
    severity: str
    message: str


@dataclass
class Tensor:
    name: str
    dtype: str
    shape: List[int]
    begin: int
    end: int


@dataclass
class Report:
    name: str
    findings: List[Finding] = field(default_factory=list)
    tensors: List[Tensor] = field(default_factory=list)

    def has_error(self) -> bool:
        return any(f.severity == 'error' for f in self.findings)


def quote(s):
    return json.dumps(s, ensure_ascii=True)


def shown(v):
    if isinstance(v, header_json.Obj): return 'a map'
    if isinstance(v, list): return 'a list'
    if v is None: return 'null'
    if v is True: return 'true'
    if v is False: return 'false'
    if isinstance(v, str): return quote(v[:20] + '...' if len(v) > 24 else v)
    s = repr(v)
    return s[:20] + '...' if len(s) > 24 else s


def counts(pairs):
    result = {}
    for key, _ in pairs:
        result[key] = result.get(key, 0) + 1
    return result


def unsigned(value):
    return type(value) is int and 0 <= value <= MAX


def shape_text(shape):
    return '[' + ','.join(str(x) for x in shape) + ']'


def check_prefix(prefix: bytes, file_size: int, name: str) -> Report:
    report = Report(name)
    def add(id, message, severity='error'):
        report.findings.append(Finding(id, severity, message))
    if file_size < 8 or len(prefix) < 8:
        add('short-file', f'file is {file_size} bytes; the 8-byte header length is missing')
        return report
    n = struct.unpack('<Q', prefix[:8])[0]
    if n > MAX_HEADER:
        add('header-length', f'header length {n} is above the library limit of 100000000')
        return report
    if n > file_size - 8 or len(prefix) - 8 < n:
        add('header-length', f'header length {n} but only {min(file_size - 8, len(prefix) - 8)} bytes follow the length')
        return report
    raw = prefix[8:8+n]
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as e:
        add('header-utf8', f'header is not UTF-8 at header byte {e.start}')
        return report
    try:
        obj = header_json.parse(text)
    except header_json.HeaderJsonError as e:
        add('header-json', str(e))
        return report
    if not isinstance(obj, header_json.Obj):
        add('header-json', f'header is {shown(obj)}, not a JSON object')
        return report
    if raw[0] != ord('{'):
        add('header-start', f'header starts with byte 0x{raw[0]:02x}, not {{', 'warning')
    end = len(raw.rstrip(b' \t\r\n'))
    for i in range(end, len(raw)):
        if raw[i] != 32:
            add('header-pad', f'padding after the JSON has byte 0x{raw[i]:02x} at header byte {i}; only 0x20 is allowed', 'warning')
            break
    totals = counts(obj.pairs)
    for key, count in totals.items():
        if count > 1:
            if key == '__metadata__': add('dup-field', f'key "__metadata__" appears {count} times')
            else: add('dup-key', f'tensor {quote(key)} appears {count} times; the library keeps the last one', 'warning')
    seen = {}
    kept = []
    for key, val in obj.pairs:
        seen[key] = seen.get(key, 0) + 1
        last = seen[key] == totals[key]
        if key == '__metadata__':
            if not last: continue
            if val is None: add('metadata-null', '__metadata__ is null, not a map of strings', 'warning')
            elif not isinstance(val, header_json.Obj): add('metadata-type', f'__metadata__ is {shown(val)}, not a map of strings')
            else:
                for k, v in val.pairs:
                    if not isinstance(v, str): add('metadata-type', f'__metadata__ value for {quote(k)} is {shown(v)}, not a string')
                for k, count in counts(val.pairs).items():
                    if count > 1: add('dup-key', f'__metadata__ key {quote(k)} appears {count} times; the library keeps the last one', 'warning')
            continue
        label = 'tensor ' + quote(key)
        if totals[key] > 1: label += f' (copy {seen[key]} of {totals[key]})'
        start = len(report.findings)
        if isinstance(val, list) and len(val) == 3:
            add('entry-list', f'{label} is a list of 3, read as [dtype, shape, data_offsets]', 'warning')
            pairs = list(zip(('dtype', 'shape', 'data_offsets'), val))
        elif isinstance(val, header_json.Obj): pairs = val.pairs
        else:
            add('entry-type', f'{label} is {shown(val)}, not a map')
            continue
        fields = ('dtype', 'shape', 'data_offsets')
        cs = counts(pairs)
        for k in fields:
            if cs.get(k, 0) > 1: add('dup-field', f'{label} has key {quote(k)} {cs[k]} times')
        for k in cs:
            if k not in fields: add('extra-key', f'{label} has extra key {quote(k)}; the library ignores it', 'warning')
        for k in fields:
            if k not in cs: add('entry-missing', f'{label} has no {quote(k)}')
        values = dict(pairs)
        dtype = values.get('dtype')
        if 'dtype' in values:
            if isinstance(dtype, header_json.Obj) and len(dtype.pairs) == 1 and dtype.pairs[0][0] in BITS and dtype.pairs[0][1] is None:
                dtype = dtype.pairs[0][0]
                add('dtype-map', f'{label} writes dtype as {{{quote(dtype)}: null}}; the library reads it as {dtype}', 'warning')
            elif not isinstance(dtype, str) or dtype not in BITS:
                if isinstance(dtype, str) and dtype.upper() in BITS:
                    add('dtype-unknown', f'{label} has dtype {shown(dtype)}; did you mean {quote(dtype.upper())}?')
                else: add('dtype-unknown', f'{label} has dtype {shown(dtype)}, not one of the 22 names')
        shape = values.get('shape')
        if 'shape' in values:
            if not isinstance(shape, list): add('shape-type', f'{label} has shape {shown(shape)}, not a list')
            else:
                for i, v in enumerate(shape):
                    if not unsigned(v):
                        add('shape-type', f'{label} shape entry {i} is {shown(v)}, not an unsigned 64-bit integer')
                        break
        offsets = values.get('data_offsets')
        if 'data_offsets' in values:
            if not isinstance(offsets, list) or len(offsets) != 2:
                desc = f'a list of {len(offsets)}' if isinstance(offsets, list) else shown(offsets)
                add('offset-type', f'{label} has data_offsets {desc}, not [BEGIN, END]')
            else:
                for i, v in enumerate(offsets):
                    if not unsigned(v):
                        add('offset-type', f'{label} data_offsets entry {i} is {shown(v)}, not an unsigned 64-bit integer')
                        break
        if not last or any(f.severity == 'error' for f in report.findings[start:]): continue
        begin, end_offset = offsets
        if begin > end_offset:
            add('begin-gt-end', f'{label} begins at {begin} after it ends at {end_offset}')
            continue
        product = 1
        for dimension in shape:
            product *= dimension
            if product > MAX: break
        if product > MAX: add('size-overflow', f'{label} element count overflows 64 bits')
        elif product * BITS[dtype] > MAX: add('size-overflow', f'{label} bit count overflows 64 bits')
        elif product * BITS[dtype] % 8: add('size-mismatch', f'{label} {dtype} shape {shape_text(shape)} is {product * BITS[dtype]} bits, not a whole number of bytes')
        elif product * BITS[dtype] // 8 != end_offset - begin: add('size-mismatch', f'{label} {dtype} shape {shape_text(shape)} needs {product * BITS[dtype] // 8} bytes; data_offsets give {end_offset - begin}')
        else: kept.append(Tensor(key, dtype, shape, begin, end_offset))
    if report.has_error(): return report
    kept.sort(key=lambda t: (t.begin, t.end, t.name))
    reach = 0
    prev = None
    for t in kept:
        if t.begin > reach:
            if prev is None: add('hole-start', f'first tensor {quote(t.name)} begins at data byte {t.begin}, not 0')
            else: add('hole', f'data bytes {reach} to {t.begin} belong to no tensor (between {quote(prev.name)} and {quote(t.name)})')
        elif t.begin < reach:
            add('overlap', f'tensor {quote(t.name)} ({t.begin} to {t.end}) starts before tensor {quote(prev.name)} ({prev.begin} to {prev.end}) ends')
        if prev is None or t.end >= reach:
            reach, prev = t.end, t
    need = 8 + n + reach
    if file_size < need: add('data-length', f'file is {need-file_size} bytes short: header and tensors need {need} bytes, file has {file_size}')
    elif file_size > need: add('data-length', f'{file_size-need} extra trailing bytes after the last tensor ends at data byte {reach}')
    if not report.has_error():
        add('summary', f'{len(kept)} tensors, {reach} data bytes, {sum(t.begin == t.end for t in kept)} empty', 'info')
        report.tensors = kept
    return report
