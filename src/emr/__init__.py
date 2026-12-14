"""EMR: Efficient and High-Fidelity Motion Retargeting for Humanoids and Dexterous Hands.

Human motion (MANO hands, SMPL-X bodies with hands, SOMA bodies, PARC parkour clips with terrain) retargeted to
robots (SHARPA Wave and Unitree Dex5-1 hands, Unitree G1 and H2 humanoids, RoboParty RP1, and humanoids with a
hand on each wrist) for dexterous, locomotion, human-object interaction and parkour (experimental) tasks, with
every optimization solved on frax (JAX kinematics, SQP with ElastiQP, and block-banded Gauss-Newton). See
:mod:`emr.params` for the registry of robots, human models and task configs and their status.

Importing the package is cheap: subpackages (and JAX / torch) are loaded on use.
"""

__version__ = "0.2.5.1"
