"""SuperMimic with a lightweight attention goal encoder over future reference frames.

World model / critic stay aligned. The actor replaces the flat goal MLP with a
single self-attention layer over the strided future reference sequence, then a
small decoder. Dims are kept small for onboard deployment.
"""
