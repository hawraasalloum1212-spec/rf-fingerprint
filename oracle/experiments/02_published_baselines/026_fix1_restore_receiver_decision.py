"""Restore the receiver's symbol-decision function (A5 redefined a function of the same name)

Stage fix1 of the ORACLE authentication pipeline (stage 26 of 82 in run order).
Source: notebook cell(s) 37. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# restore the receiver's symbol-decision function (section 2); the A5 cell had replaced it with a function of the same name
def decide(Z, name):
    P = CONST[name]; flat = Z.reshape(-1)
    if name == "BPSK": return np.where(flat.real >= 0, 1, -1).astype(complex).reshape(Z.shape)
    if name == "QPSK": return ((np.sign(flat.real) + 1j * np.sign(flat.imag)) / np.sqrt(2)).reshape(Z.shape)
    lv = np.unique(P.real); q = lambda a: lv[np.abs(a[:, None] - lv[None]).argmin(1)]
    return (q(flat.real) + 1j * q(flat.imag)).reshape(Z.shape)
