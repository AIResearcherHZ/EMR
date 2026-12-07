"""The module name of the two-stage HOI solver up to 0.1.8: :mod:`~extreme_motion_retargeting.tasks.hoi.two_stage`.

Importing ``extreme_motion_retargeting.tasks.hoi.pipeline_b`` gives that module itself (not a copy), so the old
import path, ``ArchBPipeline`` (an alias of ``TwoStagePipeline``) and patches made through it keep working.
"""

import sys

from extreme_motion_retargeting.tasks.hoi import two_stage

sys.modules[__name__] = two_stage
