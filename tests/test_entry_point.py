"""The [project.scripts] console command runs the same CLI as python3 -B -m safetensors_header_check."""
import importlib
import inspect
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "safetensors-header-check"
PACKAGE = "safetensors_header_check"
RUNS = {('samples/text.safetensors',): 1, ('samples/empty.safetensors',): 2, ('--help',): 0}


def script_target():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    match = re.search(r'^%s\s*=\s*"([\w.]+):(\w+)"\s*$' % re.escape(NAME), section, re.M)
    if match is None:
        raise AssertionError("no [project.scripts] entry for " + NAME)
    return match.group(1), match.group(2)


def run(argv):
    env = {"PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-B", *argv], cwd=ROOT, env=env, capture_output=True, text=True)


class EntryPointTests(unittest.TestCase):
    def test_script_target_needs_no_arguments(self):
        module, attr = script_target()
        self.assertTrue(module.startswith(PACKAGE + "."))
        func = getattr(importlib.import_module(module), attr)
        required = [p.name for p in inspect.signature(func).parameters.values()
                    if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        self.assertEqual(required, [])

    def test_script_matches_module_run(self):
        module, attr = script_target()
        code = "import sys; from %s import %s as f; sys.argv[0] = %r; sys.exit(f())" % (module, attr, NAME)
        for args in RUNS:
            with self.subTest(args=args):
                script = run(["-c", code, *args])
                via_module = run(["-m", PACKAGE, *args])
                self.assertEqual((script.returncode, script.stdout), (via_module.returncode, via_module.stdout))
                self.assertEqual(script.returncode, RUNS[args])


if __name__ == "__main__":
    unittest.main()
