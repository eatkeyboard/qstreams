import json
import sys
from .resource import manifest

if sys.argv[1:] == ['--manifest']:
    print(json.dumps(manifest(), ensure_ascii=True))
else:
    from .entry import install
    install()
    from qstreams_v2_32.cli import main
    raise SystemExit(main())
