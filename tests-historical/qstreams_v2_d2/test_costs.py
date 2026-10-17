import math
import pytest
from qstreams_v2_d2.costs import pilot_cost,effective_clock,profiling_admission


def test_unknown_not_multiplied_by_mhc():
    e={'MHC':{'budget_step_seconds':4.}}
    s={'MHC':{'initial_dev':{'seconds':600.},'final_dev':{'seconds':550.},'elapsed_seconds':2000.}}
    r=pilot_cost(e,s)
    assert r['known_raw_seconds']==3*(1525*4+1800+60)
    assert r['unmeasured_configs']==12 and not r['full_quote_available']
    assert len(r['rows'])==1


def test_final_forecast_requires_all_measurements():
    e={str(i):{'budget_step_seconds':1.} for i in range(13)}
    s={k:{'initial_dev':{'seconds':10.},'final_dev':{'seconds':20.},'elapsed_seconds':100.} for k in e}
    r=pilot_cost(e,s)
    assert r['full_quote_available'] and r['known_raw_seconds']==13*3*(1525+60+60)


def test_pause_does_not_reset_spent_work():
    a=effective_clock(12,7.75,0);b=effective_clock(14,7.75,2)
    assert a['used_hours']==7.75 and b['used_hours']==9.75
    assert a['excluded_hours']==b['excluded_hours']==4.25


@pytest.mark.parametrize('args',[(7,8,0),(-1,0,0),(10,1,float('nan'))])
def test_invalid_clock(args):
    with pytest.raises(ValueError):effective_clock(*args)


def test_hard_budget_and_profiling_reserve_remain():
    assert profiling_admission(8,3600,0,3600)['feasible']
    assert not profiling_admission(34,0,0,3600)['feasible']
    assert not profiling_admission(8,0,5.5,3600)['feasible']
