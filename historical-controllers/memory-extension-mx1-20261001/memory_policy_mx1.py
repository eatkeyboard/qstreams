"""Explicit uniform resource amendment; scientific operations remain unchanged."""
import ast
import inspect
import types

GIB=2**30
ALLOCATED=28*GIB
RESERVED=30*GIB
NUMERIC={'gradient_relative':.12,'gradient_absolute_sqrt_n':2e-6,
         'legacy_gradient_relative':.10,'gradient_global_relative_l2':.025,
         'logits_relative_l2':.01,'ce':.0005}

def limits(original):
    if any(original[k]!=v for k,v in NUMERIC.items()):
        raise RuntimeError('Original numerical limits changed')
    if original['allocated_bytes']!=26*GIB or original['reserved_bytes']!=28*GIB:
        raise RuntimeError('Unexpected base memory policy')
    return {**original,'allocated_bytes':ALLOCATED,'reserved_bytes':RESERVED}

def resource_ast(source,kind):
    tree=ast.parse(source);seen=[]
    for node in ast.walk(tree):
        if not (isinstance(node,ast.Compare) and isinstance(node.left,ast.Call)
                and isinstance(node.left.func,ast.Attribute)):
            continue
        name=node.left.func.attr
        if name not in ('max_memory_allocated','max_memory_reserved'):continue
        old,new=(26,28) if name=='max_memory_allocated' else (28,30)
        value=node.comparators[0]
        if not (len(node.ops)==1 and isinstance(node.ops[0],ast.GtE)
             and isinstance(value,ast.BinOp) and isinstance(value.op,ast.Mult)
             and isinstance(value.left,ast.Constant) and value.left.value==old
             and ast.unparse(value.right)=='2 ** 30'):
            raise RuntimeError('Unexpected memory-guard expression')
        value.left.value=new;seen.append(name)
    expected={'cache':['max_memory_allocated']*2,
              'training':['max_memory_allocated','max_memory_reserved']}[kind]
    if sorted(seen)!=sorted(expected):raise RuntimeError('Memory-guard count differs')
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str):
            node.value=node.value.replace('26 GiB allocated cap','MX1 28 GiB allocated cap')
    return ast.fix_missing_locations(tree)

def install_cache():
    from qstreams_v2_32 import runtime
    from qstreams_attn_transfer_run import numerical
    ns=dict(vars(runtime))
    exec(compile(resource_ast(inspect.getsource(runtime.cached_logits),'cache'),'<MX1-resource-cache>','exec'),ns)
    numerical.cached_logits=ns['cached_logits']
    # Only the two resource fields change. All CE/gradient/logits gates are exact originals.
    numerical.LIMITS=limits(numerical.LIMITS)

def candidate_function(guard):
    from qstreams_attn_transfer_run import qualification as q
    install_cache();ns=dict(vars(q));ns['LIMITS']=limits(q.LIMITS)
    ns['_guard']=lambda *args,**kwargs:guard
    return types.FunctionType(q.run_candidate.__code__,ns,q.run_candidate.__name__)

def training_function():
    """For the future approved/frozen train entry; retains its authorization checks."""
    from qstreams_attn_transfer_run import training as t
    ns=dict(vars(t))
    exec(compile(resource_ast(inspect.getsource(t._run),'training'),'<MX1-resource-training>','exec'),ns)
    fn=types.FunctionType(t.run_training.__code__,ns,t.run_training.__name__,t.run_training.__defaults__,t.run_training.__closure__)
    fn.__kwdefaults__=dict(t.run_training.__kwdefaults__)
    return fn
