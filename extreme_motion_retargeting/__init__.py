"""EMR: Efficient and High-Fidelity Motion Retargeting for Humanoids and Dexterous Hands.

Human motion (MANO hands, SMPL-X bodies with hands, SOMA bodies) retargeted to robots (SHARPA Wave
and Unitree Dex5-1 hands, Unitree G1 and H2 humanoids, and the humanoids with a hand on each wrist)
for dexterous, locomotion and human-object interaction tasks, with every optimization solved on frax
(JAX kinematics, SQP with ElastiQP). See :mod:`extreme_motion_retargeting.params` for the registry of
robots, human models and task configs and their status.

Importing the package is cheap: subpackages (and JAX / torch) are loaded on use.
"""

__version__ = "0.1.9.2"
