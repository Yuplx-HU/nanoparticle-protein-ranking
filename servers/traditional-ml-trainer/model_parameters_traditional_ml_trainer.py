"""Import shim so joblib/loky workers can unpickle this server's estimators.

Why this file exists
--------------------
``servers/*/model_parameters.py`` is a name used by several servers, so the
gateway cannot ``import model_parameters`` without risking a cross-server name
clash. It therefore loads the file with ``spec_from_file_location`` under the
unique alias ``model_parameters_traditional_ml_trainer`` and registers that alias
in ``sys.modules``.

That works inside the gateway process, but ``sys.modules`` is NOT inherited by
loky worker processes -- only ``sys.path`` is. So any estimator whose class lives
in this module fails to un-serialize in a worker::

    ModuleNotFoundError: No module named 'model_parameters_traditional_ml_trainer'

which is why ``vote`` / ``stack`` used to be pinned to ``n_jobs=1`` (forcing the
searcher to run candidates serially) while the six single models ran with
``n_jobs=6``. That was both slow and a methodological inconsistency: the two
ensembles were searched with a different degree of parallelism from the models
they are compared against.

This shim closes the gap. Because it sits next to ``model_parameters.py`` and is
named exactly like the alias, a worker's plain ``__import__`` of the alias lands
here, and the real file is then executed under that same alias -- so pickle's
``find_class`` resolves ``model_parameters_traditional_ml_trainer.<ClassName>``
correctly. The gateway only needs the containing directory on ``sys.path`` (see
``core.py``).

Nothing here changes the classes' behaviour: it is the same file, executed under
the same name, as the gateway already does.
"""
import importlib.util as _ilu
import sys as _sys
from pathlib import Path

_REAL = Path(__file__).with_name("model_parameters.py")

_spec = _ilu.spec_from_file_location(__name__, _REAL)
_mod = _ilu.module_from_spec(_spec)
# Replace the half-initialised shim module BEFORE executing, so that any
# self-referential import inside the real file resolves to the real module.
_sys.modules[__name__] = _mod
_spec.loader.exec_module(_mod)
