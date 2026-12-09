def _lcg_sbox(seed: int) -> list:
    """
    Fisher-Yates bijective 256-permutation via MMIX LCG (Knuth, Vol. 2).
    a = 6364136223846793005, c = 1442695040888963407  (published constants).
    """
    tbl = list(range(256))
    s = seed & 0xFFFFFFFFFFFFFFFF
    for i in range(255, 0, -1):
        s = (6364136223846793005 * s + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        j = (s >> 33) % (i + 1)
        tbl[i], tbl[j] = tbl[j], tbl[i]
    return tbl

_SEED_KMIX = 0x5F3759DF_1A2B3C4D   # KeyMsgMix pass-3 S-box seed (published)
_SEED_INIT = 0x9E3779B9_7F4A7C15   # InitState folding S-box seed (published)
_KMIX_SBOX = _lcg_sbox(_SEED_KMIX)
_INIT_SBOX = _lcg_sbox(_SEED_INIT)

