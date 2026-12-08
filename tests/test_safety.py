"""Tests for the SSRF guard.

All of these run offline: host names use an injected resolver, and the rest use
literal IPs, which the guard judges without DNS.
"""

from __future__ import annotations

import pytest

from deepscope.safety import UnsafeUrlError, assert_safe_url, is_blocked_ip


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",  # loopback
        "10.1.2.3",  # private
        "172.16.0.1",  # private
        "192.168.1.1",  # private
        "169.254.169.254",  # cloud metadata
        "0.0.0.0",  # this network
        "100.64.0.1",  # CGNAT
        "198.18.0.1",  # benchmarking
        "255.255.255.255",  # broadcast
        "::1",  # IPv6 loopback
        "fe80::1",  # IPv6 link-local
        "fd00::1",  # IPv6 unique-local
        "::ffff:127.0.0.1",  # IPv4-mapped loopback
        "not-an-ip",
    ],
)
def test_blocked_ips(ip: str) -> None:
    assert is_blocked_ip(ip) is True


@pytest.mark.parametrize("ip", ["8.8.8.8", "1.1.1.1", "93.184.216.34"])
def test_public_ips_allowed(ip: str) -> None:
    assert is_blocked_ip(ip) is False


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.0.10:443/",
        "https://10.0.0.5/",
    ],
)
def test_private_literal_is_rejected(url: str) -> None:
    with pytest.raises(UnsafeUrlError):
        assert_safe_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "javascript:alert(1)",
        "gopher://example.com/",
    ],
)
def test_bad_scheme_rejected(url: str) -> None:
    with pytest.raises(UnsafeUrlError):
        assert_safe_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:8080/",
        "http://example.com:22/",
        "https://localhost/",
        "http://metadata/",
        "http://printer.local/",
        "http://svc.internal/",
        "http://user:pass@example.com/",
    ],
)
def test_bad_host_or_port_rejected(url: str) -> None:
    with pytest.raises(UnsafeUrlError):
        assert_safe_url(url)


@pytest.mark.parametrize("url", ["", "   ", "not a url", "http:///nohost"])
def test_malformed_rejected(url: str) -> None:
    with pytest.raises(UnsafeUrlError):
        assert_safe_url(url)


def test_public_literal_allowed() -> None:
    assert assert_safe_url("https://8.8.8.8/") == "https://8.8.8.8/"


def test_hostname_resolved_to_private_is_rejected() -> None:
    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34", "127.0.0.1"]

    with pytest.raises(UnsafeUrlError, match="non-public"):
        assert_safe_url("https://evil.example/", resolver=resolver)


def test_hostname_resolved_to_public_is_allowed() -> None:
    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    assert assert_safe_url("https://good.example/a?b=1", resolver=resolver) == (
        "https://good.example/a?b=1"
    )


def test_unresolvable_host_is_rejected() -> None:
    def resolver(host: str, port: int) -> list[str]:
        return []

    with pytest.raises(UnsafeUrlError, match="did not resolve"):
        assert_safe_url("https://nx.example/", resolver=resolver)


def test_url_is_stripped() -> None:
    assert assert_safe_url("  https://8.8.8.8/  ") == "https://8.8.8.8/"
