"""Former name of ``tasks/hoi/two_stage.py`` (``arch_b``): this module is an alias of it."""

import sys
from extreme_motion_retargeting.tasks.hoi import two_stage

sys.modules[__name__] = two_stage
