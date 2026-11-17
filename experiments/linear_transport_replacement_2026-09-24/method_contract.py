"""Reporting and runtime checks for the unrefined primary deployment route."""
from functools import wraps

PRIMARY_METHOD={'transport_kind':'linear','strategy':'transport_no_refine','refinement_steps':0}

def guard_adapt(adapt):
    @wraps(adapt)
    def checked(strategy,*args,**kwargs):
        state=adapt(strategy,*args,**kwargs)
        if strategy==PRIMARY_METHOD['strategy']:
            assert state.steps_taken==0,'Primary transport method performed refinement'
            assert state.z.equal(state.init_z),'Primary transport coordinate changed during adaptation'
        return state
    return checked

def configure_cifar(module):
    """Clarify descriptions only; preserve route keys, budgets and computations."""
    if module.__name__=='gen_strategies':
        for name in ('STRATEGIES','ZERO_SHOT','SOURCE_CONTROL_PANEL','TRANSPORT_ONLY'):
            routes=getattr(module,name)
            for label,strategy,_ in routes:
                if label in ('transport','correct source + transport'):
                    assert strategy==PRIMARY_METHOD['strategy'],(name,label,strategy)
            setattr(module,name,[(label,strategy,
                'primary method: linear transport without refinement' if label in ('transport','correct source + transport')
                else 'separate ablation: transport followed by target-coordinate refinement' if label=='transport + refine'
                else description) for label,strategy,description in routes])
    if module.__name__ in ('gen_strategies','cifar_full_ft'):
        module.adapt=guard_adapt(module.adapt)
