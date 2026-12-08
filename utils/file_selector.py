"""Recursive file selector with glob-style include/exclude patterns."""

import fnmatch
from typing import Set
from pathlib import Path


class FileSelector:
    """Walk a directory tree and select files by glob patterns.

    Patterns match against relative paths (forward-slash style).
    Includes are unioned; excludes filter the result.
    """

    def __init__(self, base_dir: str | Path = Path(".")):
        self.base_dir = Path(base_dir).resolve()

    def _all_files(self, folder: Path) -> Set[Path]:
        files: Set[Path] = set()
        stack = [folder]
        while stack:
            current = stack.pop()
            try:
                for item in current.iterdir():
                    if item.is_file():
                        files.add(item.resolve())
                    elif item.is_dir():
                        stack.append(item)
            except (PermissionError, OSError):
                continue
        return files

    def _apply(self, files: Set[Path], patterns: list[str], include: bool) -> Set[Path]:
        if not patterns:
            return files if include else set()

        result: Set[Path] = set()
        working = files.copy()

        for pattern in patterns:
            matched: Set[Path] = set()
            for f in working:
                try:
                    rel = str(f.relative_to(self.base_dir)).replace("\\", "/")
                    if fnmatch.fnmatch(rel, pattern):
                        matched.add(f)
                except ValueError:
                    pass
            if include:
                result |= matched
            else:
                working -= matched

        return result if include else working

    def get_paths(
        self,
        includes: list[str] | None = None,
        excludes: list[str] | None = None,
    ) -> list[Path]:
        """Return sorted file paths matching the given patterns.

        Args:
            includes: Glob patterns to include (unioned). If empty, all files included.
            excludes: Glob patterns to exclude. Applied after includes.
        """
        includes = includes or []
        excludes = excludes or []

        files = self._all_files(self.base_dir)

        if includes:
            files = self._apply(files, includes, include=True)

        if excludes:
            files = self._apply(files, excludes, include=False)

        return sorted(files)
