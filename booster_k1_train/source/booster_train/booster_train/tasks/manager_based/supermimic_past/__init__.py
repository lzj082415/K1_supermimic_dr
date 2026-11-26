"""Official SuperMimic actor/critic with a past encoder inside the world model.

The policy and critic match supermimic_aligned. A second network compresses the
0.1 s-strided past gencoord window (0.9 s, 10 frames) to 32-d features. The
dynamics trunk reads that latent as part of its state at every imagined and
supervised world-model step.
"""
