"""Restore the receiver's symbol-decision function before processing new samples

Stage fix2 of the ORACLE authentication pipeline (stage 58 of 82 in run order).
Source: notebook cell(s) 87. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# restore the receiver's symbol-decision function (section 2) — the A5 cell had replaced it
def decide(Z, name):
    P = CONST[name]; flat = Z.reshape(-1)
    if name == "BPSK": return np.where(flat.real >= 0, 1, -1).astype(complex).reshape(Z.shape)
    if name == "QPSK": return ((np.sign(flat.real) + 1j * np.sign(flat.imag)) / np.sqrt(2)).reshape(Z.shape)
    lv = np.unique(P.real); q = lambda a: lv[np.abs(a[:, None] - lv[None]).argmin(1)]
    return (q(flat.real) + 1j * q(flat.imag)).reshape(Z.shape)
print("receiver decide() restored:", decide.__code__.co_argcount == 2)
