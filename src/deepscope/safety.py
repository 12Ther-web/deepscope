"""SSRF guard and fetch limits.

The URLs this agent fetches come out of search results, meaning they are
attacker-influenced input. Two examples of what must not work:

    http://169.254.169.254/latest/meta-data/   cloud metadata endpoint
    http://127.0.0.1:8501/                     this project's own Streamlit app

So the rule is: parse the URL, refuse anything that is not plain http(s) on a
normal port, and refuse any host that resolves into a non-public address. Every
redirect hop has to be re-checked too, because the first URL is often harmless
and the redirect is not. That re-check lives in ``tools/fetch.py``.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit

ALLOWED_SCHEMES = frozenset({"http", "https"})

# Ports we are willing to talk to. Restricting this removes a whole class of
# "reach an internal service on an odd port" attempts.
ALLOWED_PORTS = frozenset({80, 443})

# Ranges that ipaddress considers global in some Python versions but that have
# no business being reachable from a research agent.
EXTRA_BLOCKED = tuple(
    ipaddress.ip_network(net)
    for net in (
        "0.0.0.0/8",  # "this network"
        "100.64.0.0/10",  # carrier-grade NAT
        "192.0.0.0/24",  # IETF protocol assignments
        "198.18.0.0/15",  # benchmarking
        "240.0.0.0/4",  # reserved, includes broadcast
    )
)

_BLOCKED_HOST_SUFFIXES = (".local", ".internal", ".localhost")
_BLOCKED_HOSTS = frozenset({"localhost", "localhost.localdomain", "metadata"})


class UnsafeUrlError(ValueError):
    """Raised when a URL fails the SSRF guard."""


def is_blocked_ip(raw_ip: str) -> bool:
    """Return True when ``raw_ip`` is not a publicly routable address."""
    try:
        addr = ipaddress.ip_address(raw_ip)
    except ValueError:
        # Unparseable means we cannot vouch for it.
        return True

    # Unwrap IPv4-mapped IPv6 (::ffff:127.0.0.1) so it is judged as IPv4.
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped

    if any(addr in net for net in EXTRA_BLOCKED):
        return True
    return not addr.is_global


def _resolve(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeUrlError(f"cannot resolve host {host!r}: {exc}") from exc
    return sorted({info[4][0] for info in infos})


def assert_safe_url(url: str, *, resolver=_resolve) -> str:
    """Validate ``url`` and return it unchanged if it is safe to fetch.

    ``resolver`` is injectable so tests can run without touching DNS.

    Raises:
        UnsafeUrlError: the URL is malformed, non-http(s), on a disallowed
            port, or resolves to a non-public address.
    """
    if not isinstance(url, str) or not url.strip():
        raise UnsafeUrlError("URL is empty")
    url = url.strip()

    parts = urlsplit(url)
    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        raise UnsafeUrlError(f"scheme {parts.scheme!r} is not allowed (http/https only)")
    if "@" in parts.netloc:
        raise UnsafeUrlError("credentials in URL are not allowed")
    if not parts.hostname:
        raise UnsafeUrlError(f"URL has no host: {url!r}")

    host = parts.hostname.lower().rstrip(".")
    if host in _BLOCKED_HOSTS or host.endswith(_BLOCKED_HOST_SUFFIXES):
        raise UnsafeUrlError(f"host {host!r} is not allowed")

    try:
        port = parts.port
    except ValueError as exc:
        raise UnsafeUrlError(f"invalid port in {url!r}") from exc
    if port is None:
        port = 443 if parts.scheme.lower() == "https" else 80
    if port not in ALLOWED_PORTS:
        raise UnsafeUrlError(f"port {port} is not allowed")

    # A literal IP must be judged directly; resolving it would just echo it.
    try:
        ipaddress.ip_address(host)
    except ValueError:
        addresses = resolver(host, port)
        if not addresses:
            raise UnsafeUrlError(f"host {host!r} did not resolve to any address") from None
    else:
        addresses = [host]

    blocked = [ip for ip in addresses if is_blocked_ip(ip)]
    if blocked:
        raise UnsafeUrlError(
            f"host {host!r} resolves to non-public address(es): {', '.join(blocked)}"
        )
    return url
