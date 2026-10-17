"""Explicit entry point for the logging repair, inherited by child workers."""
import json
import sys
from .runtime import install, operations_manifest

if __name__ == '__main__':
    if sys.argv[1:] == ['--manifest']:
        print(json.dumps(operations_manifest(), ensure_ascii=True))
    else:
        install()
        from qstreams_v2_32.cli import main
        raise SystemExit(main())
