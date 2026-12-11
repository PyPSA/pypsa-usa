"""The checks of the thermal-candidate and VOM work are called where the workflow runs.

``add_extra_components.main`` and ``build_powerplants.set_parameters`` need the
full workflow inputs, so these tests read their source: each check must be
called, in the right order relative to the step it guards.
"""

import ast
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]


def _function(module: str, name: str) -> ast.FunctionDef:
    tree = ast.parse((SCRIPTS / f"{module}.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{module}.{name} not found")


def _call_lines(func: ast.FunctionDef, callee: str) -> list[int]:
    lines = []
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            target = node.func
            called = target.id if isinstance(target, ast.Name) else getattr(target, "attr", None)
            if called == callee:
                lines.append(node.lineno)
    return sorted(lines)


def _first(func, callee):
    lines = _call_lines(func, callee)
    assert lines, f"{func.name} does not call {callee}"
    return lines[0]


def test_add_extra_components_checks_the_generator_invariants_before_export():
    main = _function("add_extra_components", "main")
    attach = _first(main, "attach_generator_and_storage_options")
    check = _first(main, "check_generator_invariants")
    export = _first(main, "export_to_netcdf")
    assert attach < check < export


def test_set_parameters_applies_the_vom_fallback_after_the_decade_passes():
    func = _function("build_powerplants", "set_parameters")
    fallback = _first(func, "apply_vom_fallbacks")
    imputes = _call_lines(func, "impute_missing_plant_data")
    decade = [ln for ln in imputes if ln < fallback]
    assert len(decade) >= 3, "the three build-decade passes must run before the VOM fallback"


def _marginal_cost_assignment(func: ast.FunctionDef) -> int:
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value == "marginal_cost"
                ):
                    return node.lineno
    raise AssertionError("set_parameters does not assign plants['marginal_cost']")


def test_set_parameters_asserts_thermal_marginal_costs_once_they_are_computed():
    func = _function("build_powerplants", "set_parameters")
    assert (
        _first(func, "assert_thermal_marginal_costs")
        > _marginal_cost_assignment(func)
        > _first(func, "apply_vom_fallbacks")
    )
