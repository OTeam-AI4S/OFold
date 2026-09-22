# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Atomic file publication shared by structure, template and repository writers."""

from __future__ import annotations

import os
import secrets
import stat
from os import PathLike
from pathlib import Path


def publish(path: str | PathLike, data: bytes) -> None:
    r"""
    Replace ``path`` by ``data`` only once every byte is written (a reader never sees a partial file): a new file
    has the mode the umask (and a default ACL) leaves of 0666, a replaced one keeps its mode.
    """
    destination = Path(path)
    temporary = destination.with_name(f"{destination.name}.{secrets.token_hex(8)}")
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            if destination.exists():
                os.fchmod(stream.fileno(), stat.S_IMODE(destination.stat().st_mode))
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
