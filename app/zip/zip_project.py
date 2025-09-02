from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import os
from typing import Union

EXCLUDE_DIRS = {".ipynb_checkpoints", "__pycache__"}

def zip_files(*paths: Union[str, Path], zip_name: Union[str, Path] = "project_export.zip") -> Path:
    """
    Create a ZIP containing only the specified files/directories.
    Always excludes directories named '.ipynb_checkpoints' and '__pycache__' (at any depth).

    Example:
        zip_files("assets/nestle_hr_policy.pdf", "app", "_local-storage")
        zip_files("app", "_local-storage", zip_name="export.zip")
    """
    root = Path.cwd()
    zip_path = Path(zip_name)

    def arcname(p: Path) -> str:
        # Store paths relative to the current working directory when possible
        try:
            return p.resolve().relative_to(root).as_posix()
        except Exception:
            return p.name

    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
        for target in paths:
            p = Path(target)

            if not p.exists():
                print(f"Skipping missing path: {p}")
                continue

            if p.is_file():
                zf.write(p, arcname=arcname(p))
                continue

            if p.is_dir():
                # Walk directory, pruning excluded dirs in-place
                for base, dirnames, filenames in os.walk(p, topdown=True, followlinks=False):
                    dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
                    for name in filenames:
                        f = Path(base) / name
                        zf.write(f, arcname=arcname(f))
                continue

            print(f"Skipping unsupported path: {p}")

    return zip_path
