"""Containment check for user-supplied paths."""

from __future__ import annotations

from pathlib import Path

__all__ = ["is_safe_path"]

NUL = "\x00"


def is_safe_path(base_dir: str, user_path: str) -> bool:
    """Return True only if user_path denotes a location inside base_dir.

    user_path is interpreted relative to base_dir, never to the process
    working directory: joining first is what makes a bare name like
    "index.html" mean base_dir/index.html. Both sides are then fully
    resolved, so "..", redundant separators and symlinked parents are
    collapsed before the comparison, and an absolute user_path replaces the
    base and is therefore rejected unless it happens to sit inside it.

    Containment is tested with Path.is_relative_to, which compares whole path
    components. A string prefix test would accept /var/www-data/secret.txt
    for base /var/www.

    Returns False rather than raising for every malformed input: a guard that
    raises is a denial of service on the caller, and the caller cannot
    distinguish "unsafe" from "crashed".

    This answers a question about names, not about an open file. Between this
    call returning True and the caller opening the path, the filesystem can
    change; where that matters, open with O_NOFOLLOW and verify the handle.
    """
    if not isinstance(base_dir, str) or not isinstance(user_path, str):
        return False
    # Rejected before pathlib sees them: a NUL byte makes every later os call
    # raise, and an empty base_dir would silently resolve to the process
    # working directory, which is the opposite of a containment check.
    if not base_dir or not user_path:
        return False
    if NUL in base_dir or NUL in user_path:
        return False

    try:
        base = Path(base_dir).resolve(strict=False)
        target = (base / user_path).resolve(strict=False)
        # A base that exists and is not a directory cannot contain anything.
        # A base that does not exist yet is allowed, so the check works for
        # paths that are about to be created.
        if base.exists() and not base.is_dir():
            return False
    except (OSError, ValueError, RuntimeError):
        # OSError: unreadable parent, name too long, symlink loop.
        # ValueError: NUL slipped through, bad surrogate in the name.
        # RuntimeError: symlink recursion on older resolve() implementations.
        return False

    return target.is_relative_to(base)