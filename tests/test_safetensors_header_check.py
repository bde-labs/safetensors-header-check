"""Pinned tests. Every file is made up and built in memory."""

import ast
import io
import json
import os
import struct
import unittest

import safetensors_header_check
from safetensors_header_check.checks import BITS, MAX_HEADER
from safetensors_header_check.cli import FOOTER, USAGE, check_bytes, check_file, main, render

def mk(header, data=b"", pad=b"", length=None):
    """Build a file: 8-byte little-endian length, header bytes, padding, data."""
    if isinstance(header, bytes):
        body = header
    elif isinstance(header, str):
        body = header.encode("utf-8")
    else:
        body = json.dumps(header, separators=(",", ":")).encode("utf-8")
    body += pad
    n = len(body) if length is None else length
    return struct.pack("<Q", n) + body + data


def T(dtype, shape, offsets):
    return {"dtype": dtype, "shape": shape, "data_offsets": offsets}


A = T("F32", [2], [0, 8])
A_JSON = '{"dtype":"F32","shape":[2],"data_offsets":[0,8]}'
Z8 = bytes(8)


def out(blob):
    return render(check_bytes(blob, "f"))


def ok(text):
    return text + "f summary info: 1 tensors, 8 data bytes, 0 empty\n" + 'f tensor "a" dtype=F32 shape=[2] begin=0 end=8 bytes=8\n'


OK_A = ok("")


class ContainerTests(unittest.TestCase):
    def test_short_file(self):
        self.assertEqual(out(b"abc"), "f short-file error library=refuses: file is 3 bytes; the 8-byte header length is missing\n")

    def test_header_length_above_limit(self):
        self.assertEqual(out(mk("{}", length=MAX_HEADER + 1)), "f header-length error library=refuses: header length 100000001 is above the library limit of 100000000\n")

    def test_header_length_u64_max(self):
        self.assertEqual(out(mk("{}", length=2**64 - 1)), "f header-length error library=refuses: header length 18446744073709551615 is above the library limit of 100000000\n")

    def test_header_length_past_end(self):
        self.assertEqual(out(mk("{}", length=1000000)), "f header-length error library=refuses: header length 1000000 but only 2 bytes follow the length\n")

    def test_header_utf8(self):
        blob = mk(b'{"a\xff":' + A_JSON.encode() + b"}", Z8)
        self.assertEqual(out(blob), "f header-utf8 error library=refuses: header is not UTF-8 at header byte 3\n")

    def test_header_empty(self):
        self.assertEqual(out(mk("")), "f header-json error library=refuses: header is empty\n")
        self.assertEqual(out(mk("   ")), "f header-json error library=refuses: header is empty\n")

    def test_header_not_json(self):
        expected = "f header-json error library=refuses: header is not valid JSON\n"
        self.assertEqual(out(mk({"a": A}, Z8, b"\x00")), expected)
        self.assertEqual(out(mk({"a": A}, Z8, b"x")), expected)
        self.assertEqual(out(mk('{"a":' + A_JSON + ",}", Z8)), expected)
        self.assertEqual(out(mk(b"\xef\xbb\xbf{}")), expected)

    def test_header_not_object(self):
        self.assertEqual(out(mk("[]")), "f header-json error library=refuses: header is a list, not a JSON object\n")
        self.assertEqual(out(mk("5")), "f header-json error library=refuses: header is 5, not a JSON object\n")

    def test_nesting_127_accepted(self):
        blob = mk('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"n":' + "[" * 125 + "]" * 125 + "}}", Z8)
        self.assertEqual(out(blob), ok('f extra-key warning library=accepts: tensor "a" has extra key "n"; the library ignores it\n'))

    def test_nesting_128_refused(self):
        blob = mk('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"n":' + "[" * 126 + "]" * 126 + "}}", Z8)
        self.assertEqual(out(blob), "f header-json error library=refuses: nesting is deeper than 127 levels\n")

    def test_deep_nesting_does_not_crash(self):
        blob = mk("[" * 200000 + "]" * 200000)
        self.assertEqual(out(blob), "f header-json error library=refuses: nesting is deeper than 127 levels\n")

    def test_brackets_inside_strings_not_counted(self):
        blob = mk({"__metadata__": {"x": "[" * 300}, "a": A}, Z8)
        self.assertEqual(out(blob), OK_A)

    def test_number_out_of_range(self):
        def one(literal):
            return out(mk('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"n":' + literal + "}}", Z8))

        self.assertEqual(one("1e400"), "f header-json error library=refuses: number 1e400 is out of range\n")
        self.assertEqual(one("-1e400"), "f header-json error library=refuses: number -1e400 is out of range\n")
        self.assertEqual(one("9" * 400), "f header-json error library=refuses: number 99999999999999999999... is out of range\n")

    def test_number_range_follows_the_reader(self):
        def one(literal):
            return out(mk('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"n":' + literal + "}}", Z8))

        refused = "f header-json error library=refuses: number %s is out of range\n"
        accepted = ok('f extra-key warning library=accepts: tensor "a" has extra key "n"; the library ignores it\n')
        self.assertEqual(one("1.7976931348623158e308"), refused % "1.7976931348623158e308")
        self.assertEqual(one("179769313486231580000e288"), refused % "17976931348623158000...")
        self.assertEqual(one("1e" + "9" * 30), refused % "1e999999999999999999...")
        self.assertEqual(one("179769313486231587e291"), accepted)
        self.assertEqual(one("1.79769313486231587e308"), accepted)
        self.assertEqual(one("1.7976931348623157e308"), accepted)
        self.assertEqual(one("1e-" + "9" * 30), accepted)
        self.assertEqual(one("0e" + "9" * 30), accepted)
        self.assertEqual(one("1e" + "0" * 5000 + "5"), accepted)

    def test_nan_refused(self):
        for literal in ("NaN", "Infinity", "-Infinity"):
            blob = mk('{"__metadata__":{"x":' + literal + '},"a":' + A_JSON + "}", Z8)
            self.assertEqual(out(blob), "f header-json error library=refuses: %s is not a JSON value\n" % literal)

    def test_lone_surrogate_refused(self):
        expected = "f header-json error library=refuses: a string holds a lone surrogate escape\n"
        self.assertEqual(out(mk('{"\\ud800":' + A_JSON + "}", Z8)), expected)
        self.assertEqual(out(mk('{"\\ude00":' + A_JSON + "}", Z8)), expected)
        self.assertEqual(out(mk('{"__metadata__":{"x":"\\ud800"},"a":' + A_JSON + "}", Z8)), expected)

    def test_surrogate_pair_accepted(self):
        blob = mk('{"\\ud83d\\ude00":' + A_JSON + "}", Z8)
        self.assertEqual(out(blob), "f summary info: 1 tensors, 8 data bytes, 0 empty\n" + 'f tensor "\\ud83d\\ude00" dtype=F32 shape=[2] begin=0 end=8 bytes=8\n')

    def test_header_start(self):
        self.assertEqual(out(mk(" " + json.dumps({"a": A}), Z8)), ok("f header-start warning library=accepts: header starts with byte 0x20, not {\n"))
        self.assertEqual(out(mk("\n" + json.dumps({"a": A}), Z8)), ok("f header-start warning library=accepts: header starts with byte 0x0a, not {\n"))

    def test_header_pad(self):
        self.assertEqual(out(mk({"a": A}, Z8, b"\n")), ok("f header-pad warning library=accepts: padding after the JSON has byte 0x0a at header byte 54; only 0x20 is allowed\n"))
        self.assertEqual(out(mk({"a": A}, Z8, b"  \t\r")), ok("f header-pad warning library=accepts: padding after the JSON has byte 0x09 at header byte 56; only 0x20 is allowed\n"))

    def test_space_padding_accepted(self):
        self.assertEqual(out(mk({"a": A}, Z8, b"   ")), OK_A)


class TopLevelTests(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(out(mk({"a": A}, Z8)), OK_A)

    def test_ok_metadata(self):
        self.assertEqual(out(mk({"__metadata__": {"format": "pt"}, "a": A}, Z8)), OK_A)
        self.assertEqual(out(mk({"__metadata__": {}, "a": A}, Z8)), OK_A)

    def test_empty_object(self):
        self.assertEqual(out(mk({})), "f summary info: 0 tensors, 0 data bytes, 0 empty\n")
        self.assertEqual(out(mk({"__metadata__": {"x": "y"}})), "f summary info: 0 tensors, 0 data bytes, 0 empty\n")

    def test_dup_tensor_same(self):
        blob = mk('{"a":' + A_JSON + ',"a":' + A_JSON + "}", Z8)
        self.assertEqual(out(blob), ok('f dup-key warning library=accepts: tensor "a" appears 2 times; the library keeps the last one\n'))

    def test_dup_tensor_last_kept(self):
        first = '{"dtype":"F32","shape":[3],"data_offsets":[8,0]}'
        blob = mk('{"a":' + first + ',"a":' + A_JSON + "}", Z8)
        self.assertEqual(out(blob), ok('f dup-key warning library=accepts: tensor "a" appears 2 times; the library keeps the last one\n'))

    def test_dup_tensor_last_bad(self):
        last = '{"dtype":"F32","shape":[3],"data_offsets":[0,8]}'
        blob = mk('{"a":' + A_JSON + ',"a":' + last + "}", Z8)
        self.assertEqual(
            out(blob),
            'f dup-key warning library=accepts: tensor "a" appears 2 times; the library keeps the last one\n'
            'f size-mismatch error library=refuses: tensor "a" (copy 2 of 2) F32 shape [3] needs 12 bytes; data_offsets give 8\n',
        )

    def test_dup_tensor_every_copy_type_checked(self):
        first = '{"dtype":"F32","shape":[2],"data_offsets":[true,8]}'
        blob = mk('{"a":' + first + ',"a":' + A_JSON + "}", Z8)
        self.assertEqual(
            out(blob),
            'f dup-key warning library=accepts: tensor "a" appears 2 times; the library keeps the last one\n'
            'f offset-type error library=refuses: tensor "a" (copy 1 of 2) data_offsets entry 0 is true, not an unsigned 64-bit integer\n',
        )

    def test_dup_metadata(self):
        blob = mk('{"__metadata__":{"x":"1"},"__metadata__":{"x":"1"},"a":' + A_JSON + "}", Z8)
        self.assertEqual(out(blob), 'f dup-field error library=refuses: key "__metadata__" appears 2 times\n')

    def test_dup_metadata_key(self):
        blob = mk('{"__metadata__":{"x":"1","x":"2"},"a":' + A_JSON + "}", Z8)
        self.assertEqual(out(blob), ok('f dup-key warning library=accepts: __metadata__ key "x" appears 2 times; the library keeps the last one\n'))

    def test_metadata_null(self):
        self.assertEqual(out(mk({"__metadata__": None, "a": A}, Z8)), ok("f metadata-null warning library=accepts: __metadata__ is null, not a map of strings\n"))

    def test_metadata_not_map(self):
        self.assertEqual(out(mk({"__metadata__": [], "a": A}, Z8)), "f metadata-type error library=refuses: __metadata__ is a list, not a map of strings\n")
        self.assertEqual(out(mk({"__metadata__": "pt", "a": A}, Z8)), 'f metadata-type error library=refuses: __metadata__ is "pt", not a map of strings\n')

    def test_metadata_value_not_string(self):
        blob = mk({"__metadata__": {"step": 5, "ok": "y", "n": None}, "a": A}, Z8)
        self.assertEqual(
            out(blob),
            'f metadata-type error library=refuses: __metadata__ value for "step" is 5, not a string\n'
            'f metadata-type error library=refuses: __metadata__ value for "n" is null, not a string\n',
        )


class EntryTests(unittest.TestCase):
    def test_entry_type(self):
        self.assertEqual(out(mk({"a": 5})), 'f entry-type error library=refuses: tensor "a" is 5, not a map\n')
        self.assertEqual(out(mk({"a": None})), 'f entry-type error library=refuses: tensor "a" is null, not a map\n')

    def test_entry_list(self):
        self.assertEqual(out(mk({"a": ["F32", [2], [0, 8]]}, Z8)), ok('f entry-list warning library=accepts: tensor "a" is a list of 3, read as [dtype, shape, data_offsets]\n'))
        self.assertEqual(
            out(mk({"a": ["F32", [3], [0, 8]]}, Z8)),
            'f entry-list warning library=accepts: tensor "a" is a list of 3, read as [dtype, shape, data_offsets]\n'
            'f size-mismatch error library=refuses: tensor "a" F32 shape [3] needs 12 bytes; data_offsets give 8\n',
        )
        self.assertEqual(out(mk({"a": ["F32", [2]]}, Z8)), 'f entry-type error library=refuses: tensor "a" is a list, not a map\n')
        self.assertEqual(out(mk({"a": [[2], "F32", [0, 8]]}, Z8)), 'f entry-list warning library=accepts: tensor "a" is a list of 3, read as [dtype, shape, data_offsets]\nf dtype-unknown error library=refuses: tensor "a" has dtype a list, not one of the 22 names\nf shape-type error library=refuses: tensor "a" has shape "F32", not a list\n')

    def test_entry_missing(self):
        blob = mk({"a": {"dtype": "F32", "data_offsets": [0, 8]}}, Z8)
        self.assertEqual(out(blob), 'f entry-missing error library=refuses: tensor "a" has no "shape"\n')

    def test_dup_field(self):
        blob = mk('{"a":{"dtype":"F32","dtype":"F32","shape":[2],"data_offsets":[0,8]}}', Z8)
        self.assertEqual(out(blob), 'f dup-field error library=refuses: tensor "a" has key "dtype" 2 times\n')

    def test_extra_key(self):
        blob = mk({"a": dict(A, note="x")}, Z8)
        self.assertEqual(out(blob), ok('f extra-key warning library=accepts: tensor "a" has extra key "note"; the library ignores it\n'))

    def test_extra_values_ignored(self):
        extra = ',"n":-0,"m":' + "9" * 25 + ',"k":{"z":1,"z":2},"n":1'
        blob = mk('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]' + extra + "}}", Z8)
        self.assertEqual(
            out(blob),
            ok(
                'f extra-key warning library=accepts: tensor "a" has extra key "n"; the library ignores it\n'
                'f extra-key warning library=accepts: tensor "a" has extra key "m"; the library ignores it\n'
                'f extra-key warning library=accepts: tensor "a" has extra key "k"; the library ignores it\n'
            ),
        )

    def test_dtype_unknown(self):
        self.assertEqual(out(mk({"a": T("F33", [2], [0, 8])}, Z8)), 'f dtype-unknown error library=refuses: tensor "a" has dtype "F33", not one of the 22 names\n')
        self.assertEqual(out(mk({"a": T(5, [2], [0, 8])}, Z8)), 'f dtype-unknown error library=refuses: tensor "a" has dtype 5, not one of the 22 names\n')

    def test_dtype_case_hint(self):
        self.assertEqual(out(mk({"a": T("f32", [2], [0, 8])}, Z8)), 'f dtype-unknown error library=refuses: tensor "a" has dtype "f32"; did you mean "F32"?\n')

    def test_dtype_map(self):
        blob = mk({"a": T({"F32": None}, [2], [0, 8])}, Z8)
        self.assertEqual(out(blob), ok('f dtype-map warning library=accepts: tensor "a" writes dtype as {"F32": null}; the library reads it as F32\n'))

    def test_dtype_map_with_value_refused(self):
        blob = mk({"a": T({"F32": []}, [2], [0, 8])}, Z8)
        self.assertEqual(out(blob), 'f dtype-unknown error library=refuses: tensor "a" has dtype a map, not one of the 22 names\n')

    def test_shape_type(self):
        self.assertEqual(out(mk({"a": T("F32", 2, [0, 8])}, Z8)), 'f shape-type error library=refuses: tensor "a" has shape 2, not a list\n')
        self.assertEqual(out(mk({"a": T("F32", [-1], [0, 8])}, Z8)), 'f shape-type error library=refuses: tensor "a" shape entry 0 is -1, not an unsigned 64-bit integer\n')
        self.assertEqual(out(mk({"a": T("F32", [1, True], [0, 4])}, Z8)), 'f shape-type error library=refuses: tensor "a" shape entry 1 is true, not an unsigned 64-bit integer\n')
        self.assertEqual(out(mk({"a": T("F32", ["2"], [0, 8])}, Z8)), 'f shape-type error library=refuses: tensor "a" shape entry 0 is "2", not an unsigned 64-bit integer\n')

    def test_offset_type(self):
        def one(offsets_json):
            return out(mk('{"a":{"dtype":"F32","shape":[2],"data_offsets":' + offsets_json + "}}", Z8))

        prefix = 'f offset-type error library=refuses: tensor "a" '
        self.assertEqual(one("[0.0,8.0]"), prefix + "data_offsets entry 0 is 0.0, not an unsigned 64-bit integer\n")
        self.assertEqual(one("[-8,0]"), prefix + "data_offsets entry 0 is -8, not an unsigned 64-bit integer\n")
        self.assertEqual(one("[-0,8]"), prefix + "data_offsets entry 0 is -0.0, not an unsigned 64-bit integer\n")
        self.assertEqual(one("[0,8e0]"), prefix + "data_offsets entry 1 is 8.0, not an unsigned 64-bit integer\n")
        self.assertEqual(one("[false,8]"), prefix + "data_offsets entry 0 is false, not an unsigned 64-bit integer\n")
        self.assertEqual(one("[0,18446744073709551616]"), prefix + "data_offsets entry 1 is 1.8446744073709552e+19, not an unsigned 64-bit integer\n")
        self.assertEqual(one("[0,8,8]"), prefix + "has data_offsets a list of 3, not [BEGIN, END]\n")
        self.assertEqual(one('{"0":0,"1":8}'), prefix + "has data_offsets a map, not [BEGIN, END]\n")

    def test_begin_gt_end(self):
        self.assertEqual(out(mk({"a": T("F32", [2], [8, 0])}, Z8)), 'f begin-gt-end error library=refuses: tensor "a" begins at 8 after it ends at 0\n')

    def test_all_entry_errors_reported(self):
        blob = mk({"a": T("f32", [2], [0, 8]), "b": 5, "c": {"dtype": "U8"}}, Z8)
        self.assertEqual(
            out(blob),
            'f dtype-unknown error library=refuses: tensor "a" has dtype "f32"; did you mean "F32"?\n'
            'f entry-type error library=refuses: tensor "b" is 5, not a map\n'
            'f entry-missing error library=refuses: tensor "c" has no "shape"\n'
            'f entry-missing error library=refuses: tensor "c" has no "data_offsets"\n',
        )


class SizeTests(unittest.TestCase):
    def test_empty_tensor(self):
        self.assertEqual(out(mk({"e": T("F32", [0, 3], [0, 0])})), "f summary info: 1 tensors, 0 data bytes, 1 empty\n" + 'f tensor "e" dtype=F32 shape=[0,3] begin=0 end=0 bytes=0\n')

    def test_scalar(self):
        self.assertEqual(out(mk({"s": T("F32", [], [0, 4])}, bytes(4))), "f summary info: 1 tensors, 4 data bytes, 0 empty\n" + 'f tensor "s" dtype=F32 shape=[] begin=0 end=4 bytes=4\n')

    def test_bf16_and_bool(self):
        blob = mk({"b": T("BF16", [3], [0, 6]), "c": T("BOOL", [5], [6, 11])}, bytes(11))
        self.assertEqual(
            out(blob),
            "f summary info: 2 tensors, 11 data bytes, 0 empty\n"
            'f tensor "b" dtype=BF16 shape=[3] begin=0 end=6 bytes=6\n'
            'f tensor "c" dtype=BOOL shape=[5] begin=6 end=11 bytes=5\n',
        )

    def test_sub_byte_whole_bytes(self):
        blob = mk({"f": T("F4", [4], [0, 2]), "g": T("F6_E2M3", [4], [2, 5])}, bytes(5))
        self.assertEqual(
            out(blob),
            "f summary info: 2 tensors, 5 data bytes, 0 empty\n"
            'f tensor "f" dtype=F4 shape=[4] begin=0 end=2 bytes=2\n'
            'f tensor "g" dtype=F6_E2M3 shape=[4] begin=2 end=5 bytes=3\n',
        )

    def test_size_mismatch(self):
        self.assertEqual(out(mk({"a": T("F32", [3], [0, 8])}, Z8)), 'f size-mismatch error library=refuses: tensor "a" F32 shape [3] needs 12 bytes; data_offsets give 8\n')

    def test_sub_byte_not_whole_bytes(self):
        self.assertEqual(out(mk({"a": T("F4", [3], [0, 2])}, bytes(2))), 'f size-mismatch error library=refuses: tensor "a" F4 shape [3] is 12 bits, not a whole number of bytes\n')

    def test_overflow(self):
        self.assertEqual(out(mk({"a": T("F32", [2**32, 2**32], [0, 8])}, Z8)), 'f size-overflow error library=refuses: tensor "a" element count overflows 64 bits\n')
        self.assertEqual(out(mk({"a": T("F32", [2**62], [0, 8])}, Z8)), 'f size-overflow error library=refuses: tensor "a" bit count overflows 64 bits\n')
        self.assertEqual(out(mk({"a": T("F32", [2**63, 4, 0], [0, 0])})), 'f size-overflow error library=refuses: tensor "a" element count overflows 64 bits\n')

    def test_zero_first_no_overflow(self):
        blob = mk({"a": T("F32", [0, 2**63, 4], [0, 0])})
        self.assertEqual(out(blob), "f summary info: 1 tensors, 0 data bytes, 1 empty\n" + 'f tensor "a" dtype=F32 shape=[0,9223372036854775808,4] begin=0 end=0 bytes=0\n')

    def test_dtype_bits(self):
        expected = {
            "BOOL": 8, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "U8": 8, "I8": 8,
            "F8_E5M2": 8, "F8_E4M3": 8, "F8_E8M0": 8, "F8_E4M3FNUZ": 8, "F8_E5M2FNUZ": 8,
            "I16": 16, "U16": 16, "F16": 16, "BF16": 16, "I32": 32, "U32": 32, "F32": 32,
            "C64": 64, "F64": 64, "I64": 64, "U64": 64,
        }
        self.assertEqual(BITS, expected)
        for dtype, bits in expected.items():
            size = 8 * bits // 8
            blob = mk({"t": T(dtype, [8], [0, size])}, bytes(size))
            self.assertFalse(check_bytes(blob, "f").has_error(), dtype)


class LayoutTests(unittest.TestCase):
    def test_hole(self):
        blob = mk({"a": A, "b": T("F32", [2], [16, 24])}, bytes(24))
        self.assertEqual(out(blob), 'f hole error library=refuses: data bytes 8 to 16 belong to no tensor (between "a" and "b")\n')

    def test_hole_start(self):
        blob = mk({"a": T("F32", [2], [8, 16])}, bytes(16))
        self.assertEqual(out(blob), 'f hole-start error library=refuses: first tensor "a" begins at data byte 8, not 0\n')

    def test_overlap(self):
        blob = mk({"a": A, "b": T("F32", [2], [4, 12])}, bytes(12))
        self.assertEqual(out(blob), 'f overlap error library=refuses: tensor "b" (4 to 12) starts before tensor "a" (0 to 8) ends\n')

    def test_same_range_twice_is_overlap(self):
        blob = mk({"a": A, "b": A}, Z8)
        self.assertEqual(out(blob), 'f overlap error library=refuses: tensor "b" (0 to 8) starts before tensor "a" (0 to 8) ends\n')

    def test_empty_tensors_at_edges(self):
        blob = mk({"e": T("F32", [0], [0, 0]), "f": T("F32", [0], [0, 0]), "a": A, "z": T("U8", [0], [8, 8])}, Z8)
        self.assertEqual(
            out(blob),
            "f summary info: 4 tensors, 8 data bytes, 3 empty\n"
            'f tensor "e" dtype=F32 shape=[0] begin=0 end=0 bytes=0\n'
            'f tensor "f" dtype=F32 shape=[0] begin=0 end=0 bytes=0\n'
            'f tensor "a" dtype=F32 shape=[2] begin=0 end=8 bytes=8\n'
            'f tensor "z" dtype=U8 shape=[0] begin=8 end=8 bytes=0\n',
        )

    def test_empty_tensor_past_end(self):
        blob = mk({"a": A, "e": T("F32", [0], [12, 12])}, Z8)
        self.assertEqual(
            out(blob),
            'f hole error library=refuses: data bytes 8 to 12 belong to no tensor (between "a" and "e")\n'
            "f data-length error library=refuses: file is 4 bytes short: header and tensors need 129 bytes, file has 125\n",
        )

    def test_unsorted_entries(self):
        blob = mk({"b": T("U8", [4], [8, 12]), "a": A}, bytes(12))
        self.assertEqual(
            out(blob),
            "f summary info: 2 tensors, 12 data bytes, 0 empty\n"
            'f tensor "a" dtype=F32 shape=[2] begin=0 end=8 bytes=8\n'
            'f tensor "b" dtype=U8 shape=[4] begin=8 end=12 bytes=4\n',
        )

    def test_data_length_extra(self):
        self.assertEqual(out(mk({"a": A}, bytes(16))), "f data-length error library=refuses: 8 extra trailing bytes after the last tensor ends at data byte 8\n")
        self.assertEqual(out(mk({}, bytes(3))), "f data-length error library=refuses: 3 extra trailing bytes after the last tensor ends at data byte 0\n")

    def test_data_length_short(self):
        self.assertEqual(out(mk({"a": A}, bytes(4))), "f data-length error library=refuses: file is 4 bytes short: header and tensors need 70 bytes, file has 66\n")

    def test_layout_skipped_after_entry_error(self):
        blob = mk({"a": T("F33", [2], [0, 8]), "b": T("F32", [2], [8, 16])}, bytes(99))
        self.assertEqual(out(blob), 'f dtype-unknown error library=refuses: tensor "a" has dtype "F33", not one of the 22 names\n')

    def test_names_quoted_for_one_line(self):
        blob = mk({"a b\n": A}, Z8)
        self.assertEqual(out(blob), "f summary info: 1 tensors, 8 data bytes, 0 empty\n" + 'f tensor "a b\\n" dtype=F32 shape=[2] begin=0 end=8 bytes=8\n')


CLEAN = mk(
    '{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},'
    '"b":{"dtype":"BF16","shape":[3],"data_offsets":[16,22]},"e":{"dtype":"F32","shape":[0,3],"data_offsets":[22,22]}}',
    bytes(range(22)),
)
ACCEPTED = mk(
    ' {"__metadata__":null,"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"note":"x"},'
    '"b":{"dtype":{"U8":null},"shape":[4],"data_offsets":[8,12]},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}',
    bytes(12),
    b"\n",
)
BROKEN = mk(
    '{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]},'
    '"c":{"dtype":"U8","shape":[4],"data_offsets":[16,20]}}',
    bytes(24),
)
FILES = {"clean.safetensors": CLEAN, "accepted.safetensors": ACCEPTED, "broken.safetensors": BROKEN, "zero.safetensors": b""}

CLEAN_OUT = (
    "clean.safetensors summary info: 3 tensors, 22 data bytes, 1 empty\n"
    'clean.safetensors tensor "w" dtype=F32 shape=[2,2] begin=0 end=16 bytes=16\n'
    'clean.safetensors tensor "b" dtype=BF16 shape=[3] begin=16 end=22 bytes=6\n'
    'clean.safetensors tensor "e" dtype=F32 shape=[0,3] begin=22 end=22 bytes=0\n'
)
ACCEPTED_OUT = (
    "accepted.safetensors header-start warning library=accepts: header starts with byte 0x20, not {\n"
    "accepted.safetensors header-pad warning library=accepts: padding after the JSON has byte 0x0a at header byte 199; only 0x20 is allowed\n"
    'accepted.safetensors dup-key warning library=accepts: tensor "a" appears 2 times; the library keeps the last one\n'
    "accepted.safetensors metadata-null warning library=accepts: __metadata__ is null, not a map of strings\n"
    'accepted.safetensors extra-key warning library=accepts: tensor "a" (copy 1 of 2) has extra key "note"; the library ignores it\n'
    'accepted.safetensors dtype-map warning library=accepts: tensor "b" writes dtype as {"U8": null}; the library reads it as U8\n'
    "accepted.safetensors summary info: 2 tensors, 12 data bytes, 0 empty\n"
    'accepted.safetensors tensor "a" dtype=F32 shape=[2] begin=0 end=8 bytes=8\n'
    'accepted.safetensors tensor "b" dtype=U8 shape=[4] begin=8 end=12 bytes=4\n'
)
BROKEN_OUT = (
    'broken.safetensors overlap error library=refuses: tensor "b" (4 to 12) starts before tensor "a" (0 to 8) ends\n'
    'broken.safetensors hole error library=refuses: data bytes 12 to 16 belong to no tensor (between "b" and "c")\n'
    "broken.safetensors data-length error library=refuses: 4 extra trailing bytes after the last tensor ends at data byte 20\n"
)


class Reader(io.BytesIO):
    """An in-memory file that counts the bytes read from it."""

    def __init__(self, data):
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size=-1):
        chunk = super().read(size)
        self.bytes_read += len(chunk)
        return chunk


def fake_open(opened):
    def opener(path, mode):
        if mode != "rb" or path not in FILES:
            raise FileNotFoundError(path)
        handle = Reader(FILES[path])
        opened.append(handle)
        return handle

    return opener


def run(argv, opened=None):
    stdout, stderr = io.StringIO(), io.StringIO()
    code = main(argv, stdout, stderr, fake_open([] if opened is None else opened))
    return code, stdout.getvalue(), stderr.getvalue()


class CliTests(unittest.TestCase):
    def test_clean_file(self):
        self.assertEqual(run(["clean.safetensors"]), (0, CLEAN_OUT + FOOTER + "\n", ""))

    def test_accepted_file(self):
        self.assertEqual(run(["accepted.safetensors"]), (0, ACCEPTED_OUT + FOOTER + "\n", ""))

    def test_broken_file(self):
        self.assertEqual(run(["broken.safetensors"]), (1, BROKEN_OUT + FOOTER + "\n", ""))

    def test_check_file_matches_check_bytes(self):
        for name, data in FILES.items():
            if data:
                self.assertEqual(check_file(name, fake_open([])), check_bytes(data, name))

    def test_reads_header_only(self):
        opened = []
        run(["clean.safetensors", "accepted.safetensors", "broken.safetensors"], opened)
        self.assertEqual([h.bytes_read for h in opened], [8 + 201, 8 + 200, 8 + 162])
        self.assertEqual([len(FILES[n]) for n in ("clean.safetensors", "accepted.safetensors", "broken.safetensors")], [8 + 201 + 22, 8 + 200 + 12, 8 + 162 + 24])

    def test_long_header_length_not_read(self):
        FILES["huge.safetensors"] = mk("{}", length=MAX_HEADER + 1)
        try:
            opened = []
            code, stdout, _ = run(["huge.safetensors"], opened)
        finally:
            del FILES["huge.safetensors"]
        self.assertEqual(code, 1)
        self.assertEqual(opened[0].bytes_read, 8)

    def test_unreadable_and_empty_files(self):
        self.assertEqual(run(["missing.safetensors", "zero.safetensors"]), (2, "", "error: missing.safetensors: cannot read the file\nerror: zero.safetensors: empty file\n"))

    def test_exit_2_wins_over_1(self):
        self.assertEqual(run(["broken.safetensors", "missing.safetensors"]), (2, BROKEN_OUT + FOOTER + "\n", "error: missing.safetensors: cannot read the file\n"))

    def test_footer_once(self):
        self.assertEqual(run(["clean.safetensors", "accepted.safetensors"]), (0, CLEAN_OUT + ACCEPTED_OUT + FOOTER + "\n", ""))

    def test_usage_errors(self):
        self.assertEqual(run([]), (2, "", USAGE + "\nerror: no FILE given\n"))
        self.assertEqual(run(["--json", "clean.safetensors"]), (2, "", USAGE + "\nerror: unknown option --json\n"))
        self.assertEqual(run(["clean.safetensors", "-v"]), (2, "", USAGE + "\nerror: unknown option -v\n"))

    def test_help(self):
        self.assertEqual(run(["-h"]), (0, USAGE + "\n", ""))
        self.assertEqual(run(["--help"]), (0, USAGE + "\n", ""))
        self.assertEqual(USAGE, "usage: python3 -B -m safetensors_header_check FILE...")
        self.assertEqual(FOOTER, "not checked: tensor values (NaN or infinity are allowed by the format), whether a runtime can load the model, pickle files, other readers")


class ImportTests(unittest.TestCase):
    def test_standard_library_only(self):
        allowed = {"json", "struct", "dataclasses", "typing", "sys", "safetensors_header_check"}
        package = os.path.dirname(os.path.abspath(safetensors_header_check.__file__))
        for name in sorted(n for n in os.listdir(package) if n.endswith(".py")):
            with open(os.path.join(package, name), encoding="utf-8") as handle:
                tree = ast.parse(handle.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom):
                    roots = {(node.module or "").split(".")[0]}
                else:
                    continue
                self.assertLessEqual(roots, allowed, name)


if __name__ == "__main__":
    unittest.main()
