"""Preserve final leader and candidate identities; blend two tail rank orders."""

def fuse(final_keys, reference_keys, weight, k=3.0):
    if not 0 <= weight <= 1 or k < 0:
        raise ValueError('Invalid fusion setting')
    if not final_keys or len(set(final_keys)) != len(final_keys):
        raise ValueError('Final identities must be nonempty and unique')
    if weight == 0:
        return list(final_keys)
    ranks={key:i for i,key in enumerate(reference_keys,1) if key is not None}
    original={key:i for i,key in enumerate(final_keys,1)}
    def score(key):
        return (1-weight)/(k+original[key]) + (weight/(k+ranks[key]) if key in ranks else 0)
    return [final_keys[0]] + sorted(final_keys[1:],key=lambda key:(-score(key),original[key]))
