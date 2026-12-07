"""Parse headers while preserving object pairs and reader limits."""
import json


class HeaderJsonError(ValueError):
    pass


class Obj:
    __slots__ = ("pairs",)

    def __init__(self, pairs):
        self.pairs = pairs


MAX = 2**64 - 1
POWERS = [float("1e%d" % i) for i in range(309)]


def out_of_range(s):
    s = s.lstrip('-')
    parts = s.lower().split('e')
    whole, _, fraction = parts[0].partition('.')
    sig = exp = 0
    full = False
    for char in whole:
        digit = int(char)
        if not full and sig * 10 + digit <= MAX:
            sig = sig * 10 + digit
        else:
            full = True
            exp += 1
    for char in fraction:
        digit = int(char)
        if sig * 10 + digit > MAX:
            break
        sig = sig * 10 + digit
        exp -= 1
    if len(parts) > 1:
        written = parts[1]
        negative = written.startswith('-')
        digits = written.lstrip('+-').lstrip('0') or '0'
        if len(digits) > 10 or int(digits) > 2**31 - 1:
            return sig != 0 and not negative
        exp += (-1 if negative else 1) * int(digits)
    value = float(sig)
    while abs(exp) >= 309:
        if value == 0:
            return False
        if exp >= 0:
            return True
        value /= 1e308
        exp += 308
    return exp >= 0 and value * POWERS[exp] == float('inf')


def parse_float(s):
    if out_of_range(s):
        shown = s[:20] + '...' if len(s) > 24 else s
        raise HeaderJsonError('number %s is out of range' % shown)
    return float(s)


def parse_int(s):
    if s == '-0':
        return -0.0
    if len(s.lstrip('-')) > 20:
        return parse_float(s)
    n = int(s)
    return n if -(2**63) <= n <= MAX else parse_float(s)


def constant(s):
    raise HeaderJsonError(s + ' is not a JSON value')


def parse(text):
    if not text.strip(' \t\n\r'):
        raise HeaderJsonError('header is empty')
    depth = 0
    inside = escaped = False
    for c in text:
        if inside:
            if escaped:
                escaped = False
            elif c == '\\':
                escaped = True
            elif c == '"':
                inside = False
        elif c == '"':
            inside = True
        elif c in '[{':
            depth += 1
            if depth > 127:
                raise HeaderJsonError('nesting is deeper than 127 levels')
        elif c in ']}':
            depth -= 1
    try:
        value = json.loads(text, object_pairs_hook=Obj, parse_int=parse_int, parse_float=parse_float, parse_constant=constant)
    except json.JSONDecodeError:
        raise HeaderJsonError('header is not valid JSON')
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            try:
                item.encode('utf-8')
            except UnicodeEncodeError:
                raise HeaderJsonError('a string holds a lone surrogate escape')
        elif isinstance(item, Obj):
            for key, val in item.pairs:
                stack.extend((key, val))
        elif isinstance(item, list):
            stack.extend(item)
    return value
