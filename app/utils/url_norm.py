"""Canonical URL normalization utilities."""

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAM_PREFIXES = ("utm_", "hsa_", "mtm_", "pk_")
TRACKING_PARAM_EXACT = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "yclid",
        "igshid",
        "ref",
        "ref_src",
        "ref_url",
        "source",
        "src",
        "spm",
        "si",
        "_hsenc",
        "_hsmi",
        "mkt_tok",
        "vero_id",
        "oly_anon_id",
        "oly_enc_id",
    }
)


def is_tracking_param(name: str) -> bool:
    """Return True if query parameter is a known analytics or tracking parameter."""
    lowered = name.strip().lower()
    if lowered in TRACKING_PARAM_EXACT:
        return True
    return any(lowered.startswith(prefix) for prefix in TRACKING_PARAM_PREFIXES)


def canonicalize_url(raw_url: str) -> str:
    """Normalize a URL for reliable source deduplication.

    - Normalizes http -> https
    - Lowercases hostname and strips leading 'www.'
    - Drops default ports (:80, :443)
    - Drops fragments (#...)
    - Strips tracking query params and sorts remaining params
    - Collapses repeated slashes and strips trailing slash (except root '/')
    """
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("URL cannot be empty")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    # Normalize http -> https
    scheme = "https"

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError(f"URL is missing hostname: {raw_url!r}")
    if hostname.startswith("www.") and len(hostname) > 4:
        hostname = hostname[4:]

    port = parsed.port
    if port in (80, 443, None):
        netloc = hostname
    else:
        netloc = f"{hostname}:{port}"

    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not is_tracking_param(k)
    ]
    kept_params.sort(key=lambda item: (item[0].lower(), item[1]))
    query = urlencode(kept_params, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))
