"""Repository hygiene that keeps the code usable on someone else's machine."""
import re
import subprocess

import pytest

PERSONAL_PATH = re.compile(r"/mnt/WD|/home/[a-z]+/|/Users/[a-zA-Z]+/|C:\\\\Users")
EXTENSIONS = (".py", ".yaml", ".yml", ".sh")
MAX_FILE_MB = 10


def tracked_files(repo_root):
    try:
        result = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=repo_root,
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [repo_root / name for name in result.stdout.splitlines()]


def test_code_has_no_personal_machine_paths(repo_root):
    offenders = [str(path.relative_to(repo_root)) for path in tracked_files(repo_root)
                 if path.suffix in EXTENSIONS and path.name != "test_repository.py" and path.exists()
                 and PERSONAL_PATH.search(path.read_text(errors="ignore"))]
    assert not offenders, offenders


def test_no_large_files_are_tracked(repo_root):
    large = [str(path.relative_to(repo_root)) for path in tracked_files(repo_root)
             if path.exists() and path.stat().st_size > MAX_FILE_MB * 1024 * 1024]
    assert not large, large
