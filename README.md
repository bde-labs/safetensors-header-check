# safetensors-header-check

Find holes, overlaps and size faults in a `.safetensors` header without loading a single tensor.

[![Checks](https://github.com/bde-labs/safetensors-header-check/actions/workflows/checks.yml/badge.svg)](https://github.com/bde-labs/safetensors-header-check/actions/workflows/checks.yml) ![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue) ![Zero Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen) ![MIT License](https://img.shields.io/badge/license-MIT-green)

## Quickstart

Run directly with `uvx` or install with `pipx` (Python 3.9+, zero dependencies):

```sh
# Run without installing
uvx --from git+https://github.com/bde-labs/safetensors-header-check safetensors-header-check model.safetensors

# Or install as a CLI command
pipx install git+https://github.com/bde-labs/safetensors-header-check
safetensors-header-check model.safetensors

# Or clone the repository and run the module on the bundled synthetic samples
git clone https://github.com/bde-labs/safetensors-header-check.git && cd safetensors-header-check
python3 -B -m safetensors_header_check samples/text.safetensors
bash check
```

Output of `python3 -B -m safetensors_header_check samples/text.safetensors` (exit code 1):

```text
samples/text.safetensors header-length error library=refuses: header length 2338328219631577172 is above the library limit of 100000000
not checked: tensor values (NaN or infinity are allowed by the format), whether a runtime can load the model, pickle files, other readers
```

An offline checker for the first bytes of a `.safetensors` file: the 8-byte header length and the JSON header. It names each fault on its own line, for example a hole between two tensors, an overlap, or a size that does not match the shape. It also says whether the reference `safetensors` library (version 0.8.0, Python wheel) refuses or accepts a file with that fault.

This is an engineering demo built and tested on made-up headers only. It never reads tensor data, never loads a model, never runs pickle and never uses the network. It does not make a model safe to load.

## Use

```
python3 -B -m safetensors_header_check FILE...
```

Python 3.9 or later, standard library only. The tool reads the 8-byte length and then at most that many header bytes (at most 100,000,000). It takes the file size from the file system.

Exit codes: 0 when no file has an error, 1 when a file has an error, 2 when a file cannot be read or is empty, or on a usage error.

## Output

One line per finding: `<file> <check-id> <severity> library=refuses|accepts: <message>`.

- An `error` is a fault that makes safetensors 0.8.0 refuse the file (`library=refuses`).
- A `warning` breaks a rule of the written format, but safetensors 0.8.0 still loads the file (`library=accepts`).
- When a file has no error, a `summary` line and one `tensor` line per tensor follow, in data order.

After all files, one line lists what is not checked.

## Checks

- Container: `short-file`, `header-length`, `header-utf8`, `header-json` (also nesting deeper than 127 levels, numbers out of range by the library's own float rule, `NaN`, lone surrogate escapes), `header-start` (warning), `header-pad` (warning).
- Top level: `dup-key` (warning; the library keeps the last copy, but still type-checks every copy), `dup-field`, `metadata-null` (warning), `metadata-type`.
- Entries: `entry-type`, `entry-list` (warning; a list of 3 is read as dtype, shape and offsets), `entry-missing`, `extra-key` (warning), `dtype-unknown` (with a hint for the wrong letter case), `dtype-map` (warning), `shape-type`, `offset-type`, `begin-gt-end`.
- Sizes: `size-mismatch` (also a sub-byte total that is not whole bytes), `size-overflow`.
- Layout: `hole-start`, `hole`, `overlap`, `data-length`.

## Not checked

Tensor values (NaN or infinity are allowed by the format), whether a runtime can load the model, pickle files, and other readers. Library behaviour was measured on safetensors 0.8.0 only.

## Test

```
bash check
```

## Contributing

Bug reports and rule corrections are welcome. Open an issue at https://github.com/bde-labs/safetensors-header-check/issues, or start a
thread at https://github.com/bde-labs/safetensors-header-check/discussions. Run `bash check` before you send a change; it must exit 0.
