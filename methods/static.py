"""Static: freeze the model after window 0.

Control baseline.  The model is trained once on W_0 and **never**
updated thereafter.  Two roles in the benchmark:

1. It defines the ``M* = 0.5 * M_static`` degeneracy threshold for the
   *attribution-mass* filter — see :mod:`benchmark.degeneracy`.  Any
   adaptive method whose mean attribution mass falls below ``M*`` on a
   test window is flagged as degenerate on its own explanation and is
   excluded from the headline "best method" bolding rule.
2. It is the reference ceiling for *what*-task forgetting: the gap
   between Static's PR-AUC on ``W_k`` and any adaptive method's PR-AUC
   on ``W_k`` is the purest measure of concept-drift damage on the
   held-out evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import MethodSpec

__all__ = ["Static"]


@dataclass(frozen=True, slots=True)
class Static(MethodSpec):
    """Freeze-after-W0 control baseline."""

    KEY: ClassVar[str] = "static"
    NAME: ClassVar[str] = "Static"
    FAMILY: ClassVar[str] = "control"
    CITATION: ClassVar[str] = "This paper, §4.2 control baselines."
