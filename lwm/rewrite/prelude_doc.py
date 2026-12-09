"""The kernel helpers' description, importable without opening a session's files."""
HELPERS = '''    NAMES, SHAPES            parameter names of the action expert and their shapes
    load_original(name)      the checkpoint's tensor (float32 torch tensor)
    load(name)               the tensor as it stands (the current edit's, else the checkpoint's)
    save_edit({name: t})     put replacement tensors into the current edit (checked: shape, finite, changed; a
                             whole-matrix rescale is refused)
    drop_edit(names=None)    take tensors out of the current edit (all without names)
    edited()                 {name: tensor} of the current edit
    save_variant(label), use_variant(label), drop_variant(label), variants()    up to 4 kept copies of an edit
    fit, shift               lists of record dicts (id, suite, task, episode, query, instruction; shift: category)
    load_pass(n)             arrays of score request n ("census": the starting census)
    load_read(n)             arrays of read request n (float16)
    unit(v), mean_diff(A, B) unit vector; unit vector from mean(B) to mean(A)
    remove_direction(W, u, alpha)   W - alpha * u u^T W (u in the output space of W)
    ridge(X, Y, lam)         ridge regression matrix [d_in, d_out]
    np, torch, json, os      numpy, torch (CPU), json, os'''
