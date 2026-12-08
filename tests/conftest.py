"""Makes the TPs importable as when running each one from its folder, plus the repository root for `shared`."""
import importlib.util
import os
import sys

import matplotlib

matplotlib.use('Agg')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
for folder in ['TP1', 'TP2', 'TP3', 'TP4', os.path.join('Ejercicios', 'CLASE_12'), '']:
    path = os.path.join(ROOT, folder)
    if path not in sys.path:
        sys.path.insert(0, path)


def load(relative_path, name):
    """Imports a file whose module name repeats across the TPs (ej1.py, ej2.py, main.py) under a unique name."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relative_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
