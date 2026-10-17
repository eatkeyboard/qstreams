"""Source-bound CPU audits; unexecuted GPU work is never labeled passed."""
from pathlib import Path
import subprocess,sys,time,xml.etree.ElementTree as ET
import torch
from .artifacts import REPO,atomic_json,read_json,environment,source_manifest,utc,verify_dependency_lock
from .config import digest,protocol
from .training import configure_numerics

def cpu_audit(root):
    configure_numerics(19,'cpu');env=environment()
    if sys.version_info[:2]!=(3,12) or torch.__version__ not in ('2.12.1+cpu','2.12.1+cu130'):
        raise RuntimeError('Independent pinned Python3.12/Torch2.12.1 required')
    verify_dependency_lock('cpu' if torch.version.cuda is None else 'cloud',env['dependencies'])
    folder=root/'audits'/f'cpu-{time.time_ns()}';folder.mkdir(parents=True)
    xml=folder/'pytest.xml';source=source_manifest()
    command=[sys.executable,'-B','-m','pytest',str(REPO/'tests/qstreams_v2_32'),'-q','-o','addopts=',
             '--import-mode=importlib','-p','no:cacheprovider','--basetemp',str(folder/'tmp'),'--junitxml',str(xml)]
    result=subprocess.run(command,cwd=REPO,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (folder/'pytest.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    counts={}
    if xml.exists():
        suite=ET.parse(xml).getroot().find('testsuite')
        counts={k:int(suite.attrib.get(k,0)) for k in ('tests','failures','errors','skipped')}
    passed=(not result.returncode and counts.get('tests',0)>0 and not any(counts[k] for k in ('failures','errors','skipped'))
            and source==source_manifest())
    receipt={'status':'passed' if passed else 'failed','counts':counts,'source':source['sha256'],'protocol':digest(protocol()),
             'at':utc(),'environment':env,'log':str(folder/'pytest.log'),'gpu':'not_run','selected_development_weights':'not_run'}
    atomic_json(folder/'receipt.json',receipt);atomic_json(root/'audits/cpu.json',receipt)
    if not passed:raise RuntimeError(f'CPU audit failed: {folder}')
    return receipt

def require_cpu(root):
    value=read_json(root/'audits/cpu.json')
    if value['status']!='passed' or value['source']!=source_manifest()['sha256'] or value['protocol']!=digest(protocol()):
        raise RuntimeError('Current-source complete CPU audit required')
    return value

def require_gpu():
    import os
    owners=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    live=[int(line.strip()) for line in owners.stdout.splitlines() if line.strip().isdigit()]
    if any(pid!=os.getpid() for pid in live):raise RuntimeError(f'Another GPU compute owner exists: {live}')
    configure_numerics(19,'cuda');env=environment()
    if sys.version_info[:2]!=(3,12) or torch.__version__!='2.12.1+cu130' or env.get('capability')!=[12,0] or '5090' not in env.get('device',''):
        raise RuntimeError('Pinned CUDA13/Python3.12/Torch2.12.1 RTX5090 environment required')
    verify_dependency_lock('cloud',env['dependencies']);return env
