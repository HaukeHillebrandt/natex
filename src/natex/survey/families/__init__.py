"""One runner per method family: ``RUNNERS[name](df, intake, declared, plan, ...)``.

Every runner returns a :class:`~natex.survey.families.common.FamilyResult`; exceptions
are handled by the isolation boundary in :func:`natex.survey.runner.survey`. The last
argument, ``artifacts``, is the family's figure payload: the runner stores the arrays and
objects it has in hand, so that the figures never read the data again.
"""

from natex.survey.families.bunching import run_bunching
from natex.survey.families.common import FamilyResult
from natex.survey.families.dee import run_dee
from natex.survey.families.did import run_did
from natex.survey.families.iv import run_iv
from natex.survey.families.kink import run_kink
from natex.survey.families.rdd import run_rdd
from natex.survey.families.sc import run_sc

RUNNERS = {
    "rdd": run_rdd, "did": run_did, "kink": run_kink, "iv": run_iv, "sc": run_sc,
    "bunching": run_bunching, "dee": run_dee,
}

__all__ = ["RUNNERS", "FamilyResult"]
