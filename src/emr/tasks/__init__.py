"""Retargeting tasks.

* :mod:`~emr.tasks.dexterous`: contact-anchored dexterous hand
  retargeting (CARD objective, frax solver). Implemented.
* :mod:`~emr.tasks.locomotion`: whole-body humanoid motion retargeting
  (config-driven frax differential IK). Implemented for SOMA / SMPL-X -> Unitree G1 / H2.
* :mod:`~emr.tasks.hoi`: whole-body human-object interaction with hand pose
  (a method registry over a shared base: input, result, robots; evaluator
  :mod:`emr.eval.hoi`). Its registry entry in
  :mod:`emr.params` has no task config yet.
"""
