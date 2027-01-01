import ast
from collections import Counter
from pathlib import Path

import natex


def test_version():
    import re

    assert re.fullmatch(r"\d+\.\d+\.\d+(?:\.\w+)?", natex.__version__)


def test_kink_estimators_are_public():
    assert callable(natex.regression_kink)
    assert callable(natex.difference_in_kinks)


def _names_in(body):
    """What a module or a class defines directly. The setter of a property shares its name."""
    for node in body:
        if isinstance(node, ast.ClassDef) or isinstance(
                node, ast.FunctionDef) and not any(isinstance(d, ast.Attribute)
                                                   for d in node.decorator_list):
            yield node.name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            yield node.target.id


def test_no_name_is_defined_twice():
    """The second of two fields with one name silently takes the place of the first."""
    twice = []
    for path in sorted(Path(natex.__file__).parent.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))]:
            names = Counter(_names_in(node.body))
            twice += [f"{path.name}: {getattr(node, 'name', 'module')}.{name}"
                      for name, n in names.items() if n > 1]
    assert twice == []
