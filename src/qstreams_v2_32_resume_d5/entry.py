"""Pin the operational overlays in every child; preserve all formal denials."""
import subprocess
from . import resource
_installed=False


class ChildProxy:
    def __getattr__(self,name):return getattr(subprocess,name)
    def Popen(self,args,**kwargs):
        args=list(args)
        if '-m' in args and args[args.index('-m')+1] in ('qstreams_v2_32','qstreams_v2_32_logging','qstreams_v2_32_resume_d4'):
            args[args.index('-m')+1]='qstreams_v2_32_resume_d5'
        return subprocess.Popen(args,**kwargs)


def install():
    global _installed
    if _installed:return
    from qstreams_v2_32_resume_d4.entry import install as install_prior
    install_prior();resource.install()
    from qstreams_v2_32 import jobs,stages
    from qstreams_v2_32_logging import runtime as logging
    from .development import develop
    original_context=logging._context
    def context(task,job):
        row=original_context(task,job);auth,anchor=resource.authorization(task['root'])
        return {**row,'resume_source':auth['resume_source'],'resource_authorization_sha256':resource.sha(
            resource.Path(task['root'])/'authorization-d5.json'),'resume_anchor':anchor}
    logging._context=context
    jobs.subprocess=ChildProxy();stages.develop=develop
    _installed=True
