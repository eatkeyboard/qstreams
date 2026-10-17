import os, sys, traceback
if os.environ.get('QSTREAMS_V2_D2_MANIFEST'):
    try:
        from qstreams_v2_d2.install import install, guard_commands
        guard_commands(sys.argv)
        install(os.environ['QSTREAMS_V2_D2_MANIFEST'])
    except BaseException:
        traceback.print_exc()
        os._exit(86)
