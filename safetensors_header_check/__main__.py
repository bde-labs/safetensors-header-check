import sys
from safetensors_header_check.cli import main

sys.exit(main(sys.argv[1:], sys.stdout, sys.stderr))
