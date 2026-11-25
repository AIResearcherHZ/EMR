"""Retargeting tasks.

* :mod:`~extreme_motion_retargeting.tasks.dexterous`: contact-anchored dexterous hand
  retargeting (CARD objective, frax solver). Implemented.
* :mod:`~extreme_motion_retargeting.tasks.locomotion`: whole-body humanoid motion retargeting
  (config-driven frax differential IK). Implemented for SOMA / SMPL-X -> Unitree G1 / H2.
* :mod:`~extreme_motion_retargeting.tasks.hoi`: whole-body human-object interaction with hand pose
  (a method registry over a shared base: input, result, robots; evaluator
  :mod:`extreme_motion_retargeting.eval.hoi`). Its registry entry in
  :mod:`extreme_motion_retargeting.params` has no task config yet.
"""
