"""New process entry; original failed cloud session is never resumed in place."""
from .runtime import install
from qstreams_signed_ffn_v1.__main__ import main

if __name__=='__main__':
    install()
    main()
