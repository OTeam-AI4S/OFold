# OFold
# Copyright (C) 2026-Present  Valhalla Technology
# SPDX-License-Identifier: MIT

r"""Minimal synchronous HTTP transport shared by the MMseqs2 client and the template downloader."""

from __future__ import annotations

import base64
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class HttpResponse:
    r"""Raw HTTP response returned by a transport."""

    status: int
    body: bytes

    @property
    def text(self) -> str:
        r"""Decoded response body."""
        return self.body.decode("utf-8", "replace")


class HttpTransport(Protocol):
    r"""Minimal synchronous HTTP transport used by external search clients."""

    def __call__(
        self,
        method: str,
        url: str,
        *,
        data: Mapping[str, str] | None,
        headers: Mapping[str, str] | None,
        auth: tuple[str, str] | None,
        timeout: float,
    ) -> HttpResponse: ...


def urllib_transport(
    method: str,
    url: str,
    *,
    data: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    auth: tuple[str, str] | None = None,
    timeout: float = 6.02,
) -> HttpResponse:
    r"""Perform one HTTP request with the standard library, relying on configured environment proxies."""
    request_headers = dict(headers or {})
    if auth is not None:
        token = base64.b64encode(f"{auth[0]}:{auth[1]}".encode()).decode("ascii")
        request_headers["Authorization"] = f"Basic {token}"
    body = None if data is None else urllib.parse.urlencode(data).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=request_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return HttpResponse(int(response.status), response.read())
    except urllib.error.HTTPError as error:
        return HttpResponse(int(error.code), error.read())
    except (urllib.error.URLError, OSError) as error:
        raise OSError(str(error)) from error
