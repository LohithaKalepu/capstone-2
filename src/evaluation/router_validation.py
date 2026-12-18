
"""Shared validation for a router's exact matched-sample handoff."""
import pandas as pd

# Identify each forecast uniquely across evaluation and router outputs.
KEYS = ['ticker', 'date', 'target_end_date']
REQUIRED = KEYS + ['routed_probability', 'llm_called']


# Require one valid routing decision per matched evaluation forecast.
def validate_router(evaluation, router):
    if not set(KEYS).issubset(evaluation.columns):
        raise ValueError('Missing evaluation key columns')
    if not set(REQUIRED).issubset(router.columns):
        raise ValueError(f'Router file must include: {REQUIRED}')
    for name, frame in [('Evaluation', evaluation), ('Router', router)]:
        if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
            raise ValueError(f'{name}: missing or duplicate keys')
    # Keep required fields and verify probabilities and binary call flags.
    router = router[REQUIRED].copy()
    if not router['routed_probability'].between(0, 1).all():
        raise ValueError('Router probabilities must be between 0 and 1')
    if not router['llm_called'].isin([0, 1]).all():
        raise ValueError('llm_called must be 0 or 1')
    if len(router) != len(evaluation):
        raise ValueError('Router must cover the same evaluation sample')
    # Join by exact forecast keys, not by row order.
    merged = evaluation.merge(router, on=KEYS, how='left', validate='one_to_one', indicator=True)
    if not merged['_merge'].eq('both').all():
        raise ValueError('Router keys do not match evaluation keys')
    return merged.drop(columns='_merge')


def attach_phase2_reference(evaluation, path):
    """Attach the router developer's own probability scales by exact forecast key."""
    # Load optional Phase 2 judge probabilities for the same sample.
    reference = pd.read_csv(path)
    cols = ['phase2_stat_probability', 'phase2_claude_probability']
    for col in cols:
        if col not in reference or not reference[col].between(0, 1).all():
            raise ValueError(f'Invalid Phase 2 reference probability: {col}')
    if len(reference) != len(evaluation):
        raise ValueError('Phase 2 reference must cover the same sample')
    if reference[KEYS].isna().any().any() or reference.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate Phase 2 reference keys')
    # Reject missing or mismatched Phase 2 forecast keys.
    result = evaluation.merge(reference[KEYS + cols], on=KEYS,
                              how='left', validate='one_to_one', indicator=True)
    if not result['_merge'].eq('both').all():
        raise ValueError('Phase 2 reference keys do not match evaluation')
    return result.drop(columns='_merge')
