"""K1 tracker with an official world model and a sensor-history Gaussian policy.

The world model, critic, gencoord state, and strided joint targets follow
supermimic_aligned. The actor instead reads ten noisy sensor frames and a
reference-only orientation window.
"""
