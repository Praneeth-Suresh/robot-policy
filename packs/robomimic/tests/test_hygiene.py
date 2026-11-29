"""The lab's code rules, applied to this pack: size limits, `__all__`, typed public API."""

import ast
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "gsp_lab_robomimic"
MAX_MODULE_LINES = 400
MAX_FUNCTION_LINES = 50
H5PY_MODULE = "demonstrations.py"
HEAVY = ("numpy", "torch", "h5py", "robosuite", "robomimic", "mujoco", "scipy", "cv2", "gym")


def _modules() -> list[Path]:
    return sorted(PACKAGE.glob("*.py"))


def _imports(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def _top_level_imports(tree: ast.Module) -> set[str]:
    return _imports(ast.Module(body=[node for node in tree.body
                                     if isinstance(node, (ast.Import, ast.ImportFrom))],
                               type_ignores=[]))


class PackHygieneTests(unittest.TestCase):
    def test_modules_stay_under_the_line_limit_and_declare_all(self) -> None:
        for path in _modules():
            with self.subTest(module=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertLessEqual(len(text.splitlines()), MAX_MODULE_LINES)
                tree = ast.parse(text)
                names = [target.id for node in tree.body if isinstance(node, ast.Assign)
                         for target in node.targets if isinstance(target, ast.Name)]
                if path.name != "__init__.py":
                    self.assertIn("__all__", names)

    def test_functions_stay_under_the_line_limit_and_public_ones_are_typed(self) -> None:
        for path in _modules():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                with self.subTest(function=f"{path.name}:{node.name}"):
                    self.assertLessEqual(node.end_lineno - node.lineno + 1, MAX_FUNCTION_LINES)
                    if node.name.startswith("_") and node.name != "__init__":
                        continue
                    self.assertIsNotNone(node.returns, "missing return annotation")
                    arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
                    for argument in arguments:
                        if argument.arg not in ("self", "cls"):
                            self.assertIsNotNone(argument.annotation, argument.arg)

    def test_heavy_packages_are_never_imported_at_module_level(self) -> None:
        for path in _modules():
            with self.subTest(module=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                self.assertEqual(_top_level_imports(tree) & set(HEAVY), set())

    def test_h5py_is_imported_only_by_the_demonstration_reader(self) -> None:
        for path in _modules():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            with self.subTest(module=path.name):
                if path.name == H5PY_MODULE:
                    self.assertIn("h5py", _imports(tree))
                else:
                    self.assertNotIn("h5py", _imports(tree))


if __name__ == "__main__":
    unittest.main()
