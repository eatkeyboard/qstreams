"""Partial coverage is uncertainty, not six copies of the slowest controller."""
import math


def pilot_cost(executions, smokes):
    rows=[]
    for key, execution in executions.items():
        smoke=smokes[key]
        prefix=max(smoke['initial_dev']['seconds'],smoke['final_dev']['seconds'])
        # Initial, step1000 and final prefix evaluation per 1525-step LR pilot.
        # Setup/checkpoint allowance is explicit; selected overheads replace this
        # provisional value for the later formal quote.
        setup=max(60.,smoke.get('job_wall_seconds',smoke['elapsed_seconds'])-smoke['elapsed_seconds'])
        raw=3*(1525*execution['budget_step_seconds']+3*prefix+setup)
        if not math.isfinite(raw) or raw<0:raise ValueError('Invalid measured development cost')
        rows.append({'condition':key,'training_seconds':3*1525*execution['budget_step_seconds'],
                     'prefix_seconds':9*prefix,'setup_saving_allowance_seconds':3*setup,'raw_seconds':raw})
    return {'measured_configs':len(rows),'unmeasured_configs':13-len(rows),'rows':rows,
            'known_raw_seconds':sum(x['raw_seconds'] for x in rows),
            'full_quote_available':len(rows)==13}


def effective_clock(raw_used, stop_used, resume_elapsed):
    if not all(math.isfinite(x) and x>=0 for x in (raw_used,stop_used,resume_elapsed)):
        raise ValueError('Invalid clock values')
    used=stop_used+resume_elapsed
    if raw_used+1e-6<used:raise ValueError('Excluded interval cannot be negative')
    return {'used_hours':used,'remaining_hours':36-used,'excluded_hours':max(0.,raw_used-used),
            'physical_used_hours':raw_used,'allocation_hours':36}


def profiling_admission(used, known_raw, phase_elapsed, next_config_seconds):
    """Authorize only the next bounded measurement, with known work and closeout reserved."""
    if any(not math.isfinite(x) or x<0 for x in (used,known_raw,phase_elapsed,next_config_seconds)):
        raise ValueError('Invalid phase estimate')
    forecast=used+1.25*(known_raw+next_config_seconds+6*3600)/3600
    return {'projected_known_plus_next_hours':forecast,'within_cap':forecast<=36,
            'profiling_window_hours':6.,'within_profiling_window':phase_elapsed+next_config_seconds/3600<=6,
            'full_remaining_cost':'unknown_until_all_13_measured',
            'unknown_conditions_treated_as_zero':False,'safety_factor':1.25,
            'feasible':forecast<=36 and phase_elapsed+next_config_seconds/3600<=6}
