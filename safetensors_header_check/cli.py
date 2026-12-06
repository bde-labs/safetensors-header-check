"""Read files and render header reports."""
import struct
import sys
from safetensors_header_check.checks import MAX_HEADER, check_prefix, quote, shape_text

USAGE = 'usage: python3 -B -m safetensors_header_check FILE...'
FOOTER = 'not checked: tensor values (NaN or infinity are allowed by the format), whether a runtime can load the model, pickle files, other readers'


class InputError(Exception):
    pass


def check_bytes(data, name):
    return check_prefix(data, len(data), name)


def check_file(path, opener=open):
    try:
        with opener(path, 'rb') as handle:
            size = handle.seek(0, 2)
            handle.seek(0)
            if size == 0:
                raise InputError('empty file')
            prefix = handle.read(8)
            if len(prefix) == 8:
                n = struct.unpack('<Q', prefix)[0]
                if 0 < n <= MAX_HEADER and n <= size - 8:
                    prefix += handle.read(n)
            return check_prefix(prefix, size, path)
    except OSError:
        raise InputError('cannot read the file')


def render(report):
    lines = []
    for f in report.findings:
        status = {'error': ' library=refuses:', 'warning': ' library=accepts:', 'info': ':'}[f.severity]
        lines.append(f'{report.name} {f.check_id} {f.severity}{status} {f.message}\n')
    for t in report.tensors:
        lines.append(f'{report.name} tensor {quote(t.name)} dtype={t.dtype} shape={shape_text(t.shape)} begin={t.begin} end={t.end} bytes={t.end-t.begin}\n')
    return ''.join(lines)


def main(argv, stdout, stderr, opener=open):
    if argv in (['-h'], ['--help']):
        stdout.write(USAGE + '\n')
        return 0
    if not argv:
        stderr.write(USAGE + '\nerror: no FILE given\n')
        return 2
    for arg in argv:
        if arg.startswith('-'):
            stderr.write(USAGE + '\nerror: unknown option ' + arg + '\n')
            return 2
    status = 0
    printed = False
    for path in argv:
        try:
            report = check_file(path, opener)
        except InputError as e:
            stderr.write(f'error: {path}: {e}\n')
            status = 2
            continue
        stdout.write(render(report))
        printed = True
        if report.has_error() and status == 0:
            status = 1
    if printed:
        stdout.write(FOOTER + '\n')
    return status


def main_cli() -> int:
    """Console-script entry point: run main() on the process arguments and streams."""
    return main(sys.argv[1:], sys.stdout, sys.stderr)
