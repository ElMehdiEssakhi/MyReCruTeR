"""Offer web import: URL fetch -> main-text extraction -> existing offer parser.

CLI-only front door (``scrape-offers`` / ``import-offer``): nothing here
accepts an arbitrary URL from an HTTP request. Manual imports are limited
to an allowlist of job-site domains over HTTPS, resolved once and checked
for private/reserved addresses, and the connection is pinned to a validated
IP (no second DNS lookup, so DNS cannot be swapped after validation).
Redirects are followed manually and re-validated at every hop.

Auto-discovered sources are Rekrute and MarocAnnonces (public
listing/detail pages with numeric offer IDs). Sites that block automated
fetching (observed: emploi.ma, ma.indeed.com return 403; stagiaires.ma
403) are not auto-discovered. For LinkedIn/Stagiaires the supported path
is manual: paste the ad text (``--text`` / ``--text-file``) or fetch a
public page with ``--url``.
Fetched/cleaned text is saved under ``offers_raw_dir`` (gitignored runtime
data, like ``data/mail``); the rows themselves go through the existing
``app.services.offers.create_offer`` path unchanged (same parser, same
deterministic matching). Site-specific HTML handling is confined to link
discovery (Rekrute offer IDs) and to recognising the page's title/main
zones; the content itself is structured only by the generic offer parser.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import http.client
import ipaddress
import logging
import re
import socket
import ssl
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlsplit

logger = logging.getLogger(__name__)

REKRUTE_BASE = "https://www.rekrute.com"
REKRUTE_LISTING = REKRUTE_BASE + "/fr/offres.html?s=2&o=1&p={page}"

# Browser-compatible but identifiable: Rekrute rejects obvious bot agents
# with a 403 page, so the token names the tool after the browser string
# instead of pretending to parse as a crawler.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 "
    "MyReCruTeR-ATS/1.0 (scrape-offers; local deployment)"
)

ALLOWED_HOSTS = frozenset(
    {
        "rekrute.com",
        "www.rekrute.com",
        "marocannonces.com",
        "www.marocannonces.com",
        "stagiaires.ma",
        "www.stagiaires.ma",
        "linkedin.com",
        "www.linkedin.com",
    }
)

SOURCE_BY_HOST = {
    "rekrute.com": "rekrute",
    "www.rekrute.com": "rekrute",
    "marocannonces.com": "marocannonces",
    "www.marocannonces.com": "marocannonces",
    "stagiaires.ma": "stagiaires",
    "www.stagiaires.ma": "stagiaires",
    "linkedin.com": "linkedin",
    "www.linkedin.com": "linkedin",
}

MAROCANNONCES_BASE = "https://www.marocannonces.com"
MAROCANNONCES_LISTING = (
    MAROCANNONCES_BASE + "/categorie/309/Emploi/Offres-emploi.html"
)

_REDIR_STATUS = {301, 302, 303, 307, 308}
_MIN_TEXT_CHARS = 50

# Elements whose text is never offer content.
_SKIP_TAGS = {
    "script", "style", "nav", "header", "footer", "aside", "form",
    "button", "select", "textarea", "svg", "noscript", "iframe", "dialog",
}
_BLOCK_TAGS = {
    "p", "div", "li", "section", "article", "tr", "blockquote",
    "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "table",
}
_VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}

# Lines (folded, lowercase) dropped by the generic cleaner: site chrome,
# sharing/follow widgets, and footer link-roll beginnings that a page's
# <main> slice could still contain on other sites.
_DROP_EXACT = {
    "", "accueil", "j'aime", "suivre l'entreprise",
    "voir toutes les annonces du client", "voir sur la carte",
    "partager cette offre", "partager", "navigation rapide",
    "retrouvez-nous sur les réseaux sociaux",
    "les offres par fonction", "les offres par secteur",
    "les offres par ville",
    "se connecter", "je me connecte", "créer un compte",
    # MarocAnnonces header/breadcrumb chrome (exact menu labels only;
    # ad body lines are never exactly these words).
    "mes favoris", "mon compte", "connexion", "inscription", "faq", "contact",
    "maroc annonces.com", "auto-moto", "immobilier", "multi services",
    "ventes diverses", "multimédia", "boutiques recruteurs",
    "vente immobilier", "location immobilier", "emploi",
    "offres emploi", ">",
}
_DROP_PREFIXES = (
    "copyright", "offre d'emploi:", "emploi ", "©",
    # Publication metadata lines the parsers mistake for a company name.
    "publiée le", "publiee le", "vue:", "annonce n°",
)
_CUT_MARKERS = (
    "offres similaires", "annonces similaires", "similar offers",
    "offres qui pourraient vous intéresser",
    # MarocAnnonces footer blocks that follow the ad body.
    "offres emploi par ville", "voulez-vous les rejoindre",
    "publiez votre annonce", "tous droits reserves", "nos clients voir plus",
)


class ScrapeError(RuntimeError):
    """Sanitized fetch/import failure; ``code`` is safe to log/return."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass
class FetchedPage:
    url: str
    text: str
    content_type: str = ""


@dataclass
class OfferLink:
    url: str
    external_id: str = ""


@dataclass
class ScrapeReport:
    source: str = ""
    dry_run: bool = False
    discovered: int = 0
    imported: int = 0
    duplicate: int = 0
    failed: int = 0
    errors: dict[str, int] = field(default_factory=dict)
    urls: list[str] = field(default_factory=list)

    def count_error(self, code: str) -> None:
        self.errors[code] = self.errors.get(code, 0) + 1

    def summary(self) -> str:
        reasons = ",".join(
            f"{code}={count}" for code, count in sorted(self.errors.items())
        )
        return (
            f"source={self.source} dry_run={str(self.dry_run).lower()} "
            f"discovered={self.discovered} imported={self.imported} "
            f"duplicate={self.duplicate} failed={self.failed} "
            f"reasons={reasons or '-'}"
        )


# ---------------------------------------------------------------------------
# URL validation (SSRF guard) and pinned fetch
# ---------------------------------------------------------------------------


def validate_offer_url(url: str, *, allowed_hosts: frozenset[str] = ALLOWED_HOSTS):
    """Return the split URL if it is an allowlisted HTTPS offer URL."""
    parts = urlsplit(url.strip())
    if parts.scheme != "https":
        raise ScrapeError("url_not_https")
    host = (parts.hostname or "").lower()
    if host not in allowed_hosts:
        raise ScrapeError("url_host_not_allowed")
    if parts.username or parts.password:
        raise ScrapeError("url_userinfo_not_allowed")
    if parts.port not in (None, 443):
        raise ScrapeError("url_port_not_allowed")
    return parts


def _validated_ips(host: str, resolver) -> list[str]:
    try:
        infos = resolver(host, 443, type=socket.SOCK_STREAM)
    except Exception as exc:
        raise ScrapeError("dns_failed") from exc
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        ip = sockaddr[0] if sockaddr else ""
        if ip and ip not in ips:
            ips.append(ip)
    if not ips:
        raise ScrapeError("dns_failed")
    for ip in ips:
        addr = ipaddress.ip_address(ip)
        if not addr.is_global:
            raise ScrapeError("private_ip_blocked")
    return ips


class PinnedHttpsFetcher:
    """HTTPS GET pinned to a validated IP with manual redirect re-checks."""

    def __init__(
        self,
        *,
        user_agent: str = USER_AGENT,
        timeout: float = 20.0,
        max_bytes: int = 2 * 1024 * 1024,
        allowed_hosts: frozenset[str] = ALLOWED_HOSTS,
        resolver: Callable | None = None,
        transport: Callable | None = None,
        max_redirects: int = 5,
    ) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.allowed_hosts = allowed_hosts
        self.resolver = resolver or socket.getaddrinfo
        # transport(ip, host, target) -> (status, headers dict lower-case, body)
        # Injectable for tests; the socket/TLS path below is the real one.
        self.transport = transport
        self.max_redirects = max_redirects

    def fetch(self, url: str) -> FetchedPage:
        current = url.strip()
        for _ in range(self.max_redirects + 1):
            parts = validate_offer_url(current, allowed_hosts=self.allowed_hosts)
            host = (parts.hostname or "").lower()
            ip = _validated_ips(host, self.resolver)[0]
            target = parts.path or "/"
            if parts.query:
                target += "?" + parts.query
            status, headers, body = self._request_once(ip, host, target)
            if status in _REDIR_STATUS:
                location = headers.get("location", "")
                if not location:
                    raise ScrapeError("redirect_without_location")
                current = urljoin(current, location)
                continue
            if status != 200:
                raise ScrapeError(f"http_status_{status}")
            content_type = headers.get("content-type", "")
            if content_type and not (
                "text/html" in content_type or "text/plain" in content_type
            ):
                raise ScrapeError("bad_content_type")
            if len(body) > self.max_bytes:
                raise ScrapeError("too_large")
            return FetchedPage(
                url=current,
                text=_decode_body(body, content_type),
                content_type=content_type,
            )
        raise ScrapeError("too_many_redirects")

    def _request_once(self, ip: str, host: str, target: str):
        if self.transport is not None:
            return self.transport(ip, host, target)
        context = ssl.create_default_context()
        raw = socket.create_connection((ip, 443), timeout=self.timeout)
        try:
            sock = context.wrap_socket(raw, server_hostname=host)
            request = (
                f"GET {target} HTTP/1.1\r\n"
                f"Host: {host}\r\n"
                f"User-Agent: {self.user_agent}\r\n"
                "Accept: text/html,application/xhtml+xml,text/plain\r\n"
                "Accept-Language: fr-FR,fr;q=0.9,en;q=0.8\r\n"
                "Connection: close\r\n\r\n"
            )
            sock.sendall(request.encode("utf-8"))
            response = http.client.HTTPResponse(sock, method="GET")
            response.begin()
            headers = {k.lower(): v for k, v in response.getheaders()}
            if response.length is not None and response.length > self.max_bytes:
                raise ScrapeError("too_large")
            body = response.read(self.max_bytes + 1)
            return response.status, headers, body
        except ScrapeError:
            raise
        except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
            raise ScrapeError("connect_failed") from exc
        finally:
            try:
                raw.close()
            except OSError:
                pass


def _decode_body(body: bytes, content_type: str) -> str:
    charset = ""
    m = re.search(r"charset=([\w\-]+)", content_type, re.I)
    if m:
        charset = m.group(1)
    if not charset:
        m = re.search(
            rb"<meta[^>]+charset=([\w\-]+)", body[:4096], re.I
        )
        if m:
            charset = m.group(1).decode("ascii", "ignore")
    for enc in (charset, "utf-8", "cp1252"):
        if not enc:
            continue
        try:
            return body.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return body.decode("utf-8", errors="replace")


def source_for_url(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return SOURCE_BY_HOST.get(host, "manual")


# ---------------------------------------------------------------------------
# HTML -> offer text (generic chrome stripping + Rekrute title/main zones)
# ---------------------------------------------------------------------------


class _OfferTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._stack: list[tuple[str, bool, bool, bool, bool]] = []
        # (tag, is_skip, is_main_root, is_title_root, is_profil_root)
        self.title_lines: list[str] = []
        self.main_lines: list[str] = []
        self.profil_lines: list[str] = []
        self.all_lines: list[str] = []
        self.doc_title: str = ""
        self._buf_title: list[str] = []
        self._buf_main: list[str] = []
        self._buf_profil: list[str] = []
        self._buf_all: list[str] = []
        self._buf_doctitle: list[str] = []

    def _flags(self) -> tuple[bool, bool, bool, bool]:
        skip = main = title = profil = False
        profil_idx = next(
            (i for i, item in enumerate(self._stack) if item[4]), None
        )
        for idx, (_tag, is_skip, is_main, is_title, is_profil) in enumerate(
            self._stack
        ):
            # Inside the profil card, ancestor chrome tags (e.g. the
            # sidebar <aside>) must not suppress the card's own text.
            if profil_idx is None or idx >= profil_idx:
                skip = skip or is_skip
            main = main or is_main
            title = title or is_title
            profil = profil or is_profil
        return skip, main, title, profil

    def _flush(self) -> None:
        for buf, out in (
            (self._buf_title, self.title_lines),
            (self._buf_main, self.main_lines),
            (self._buf_profil, self.profil_lines),
            (self._buf_all, self.all_lines),
        ):
            if buf:
                line = re.sub(r"\s+", " ", "".join(buf)).strip()
                buf.clear()
                if line:
                    out.append(line)

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _BLOCK_TAGS or tag == "br":
            self._flush()
        if tag in _VOID_TAGS:
            return
        attr = dict(attrs)
        is_main = tag == "main"
        is_title = attr.get("id") == "BlocTitreAnnonce"
        # Rekrute puts the PROFIL RECHERCHE card in the sidebar, outside
        # <main>; capture it as its own zone so contract/experience land.
        is_profil = attr.get("id") == "BloccoupdoeilDetail"
        self._stack.append(
            (tag, tag in _SKIP_TAGS, is_main, is_title, is_profil)
        )

    def handle_startendtag(self, tag: str, attrs) -> None:
        if tag in _BLOCK_TAGS or tag == "br":
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in _BLOCK_TAGS:
            self._flush()
        elif tag == "a" and any(item[3] or item[4] for item in self._stack):
            # Title-zone action links (like/follow/see-all) sit inline in a
            # block; flushing per link lets the cleaner drop them by line.
            self._flush()
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == tag:
                del self._stack[idx:]
                break

    def handle_data(self, data: str) -> None:
        if not data.strip():
            return
        if self._stack and self._stack[-1][0] == "title":
            self._buf_doctitle.append(data)
            return
        skip, in_main, in_title, in_profil = self._flags()
        if skip:
            return
        text = data if data.endswith(" ") else data + " "
        self._buf_all.append(text)
        if in_main:
            self._buf_main.append(text)
        if in_title:
            self._buf_title.append(text)
        if in_profil:
            self._buf_profil.append(text)

    def finish(self) -> None:
        self._flush()
        self.doc_title = re.sub(r"\s+", " ", "".join(self._buf_doctitle)).strip()


def _fold(line: str) -> str:
    folded = html_lib.unescape(line).lower()
    folded = "".join(
        ch for ch in folded
        if ch.isascii() or ch in "éèàç"
    )
    return re.sub(r"\s+", " ", folded).strip()


def clean_offer_lines(lines: list[str]) -> list[str]:
    cleaned: list[str] = []
    for raw in lines:
        line = re.sub(r"\s+", " ", html_lib.unescape(raw)).strip()
        folded = _fold(line)
        if folded in _DROP_EXACT:
            continue
        if any(folded.startswith(p) for p in _DROP_PREFIXES):
            continue
        if any(marker in folded for marker in _CUT_MARKERS):
            break
        if "navigation rapide" in folded or folded.startswith("copyright"):
            break
        cleaned.append(line)
    return cleaned


def extract_offer_text(page_html: str) -> str:
    """Extract readable offer text: title zone + main zone, chrome stripped."""
    parser = _OfferTextExtractor()
    parser.feed(page_html)
    parser.finish()
    if parser.title_lines or parser.main_lines or parser.profil_lines:
        main_clean = clean_offer_lines(parser.main_lines)
        # If a layout nests the profil card inside <main>, avoid repeats.
        profil_extra = [
            ln for ln in clean_offer_lines(parser.profil_lines)
            if ln not in main_clean
        ]
        lines = (
            clean_offer_lines(parser.title_lines) + main_clean + profil_extra
        )
    else:
        lines = clean_offer_lines(parser.all_lines)
    # De-duplicate consecutive repeats (title often repeats in breadcrumb).
    deduped: list[str] = []
    for line in lines:
        if not deduped or deduped[-1] != line:
            deduped.append(line)
    return "\n".join(deduped).strip()


# ---------------------------------------------------------------------------
# Rekrute discovery (link/ID discovery only; content is parsed generically)
# ---------------------------------------------------------------------------

_REKRUTE_LINK_RE = re.compile(
    r'href="(/fr/offre-emploi[^"]+?-\d+\.html)(?:#[^"]*)?"', re.I
)


def discover_rekrute_links(page_html: str) -> list[OfferLink]:
    links: dict[str, OfferLink] = {}
    for path in _REKRUTE_LINK_RE.findall(page_html):
        url = REKRUTE_BASE + path.split("#")[0]
        m = re.search(r"-(\d+)\.html$", path)
        links.setdefault(
            url, OfferLink(url=url, external_id=m.group(1) if m else "")
        )
    return list(links.values())


def rekrute_listing_url(page: int) -> str:
    return REKRUTE_LISTING.format(page=max(1, page))


_MAROCANNONCES_LINK_RE = re.compile(
    r'href="(?:https://www\.marocannonces\.com)?'
    r'(/?categorie/309/Offres-emploi/annonce/(\d+)/[^"]+\.html)"',
    re.I,
)


def discover_marocannonces_links(page_html: str) -> list[OfferLink]:
    links: dict[str, OfferLink] = {}
    for path, external_id in _MAROCANNONCES_LINK_RE.findall(page_html):
        url = urljoin(MAROCANNONCES_BASE + "/", path)
        links.setdefault(url, OfferLink(url=url, external_id=external_id))
    return list(links.values())


def marocannonces_listing_url(page: int) -> str:
    if page <= 1:
        return MAROCANNONCES_LISTING
    return MAROCANNONCES_LISTING[:-5] + f"/{page}.html"


# Auto-discovered sources: listing URL per page + link discovery only.
# Content extraction/parsing stays generic (see extract_offer_text).
SCRAPE_SOURCES = ("rekrute", "marocannonces")


def scrape_listing_url(source: str, page: int) -> str:
    if source == "rekrute":
        return rekrute_listing_url(page)
    if source == "marocannonces":
        return marocannonces_listing_url(page)
    raise ScrapeError("unsupported_source")


def discover_source_links(source: str, page_html: str) -> list[OfferLink]:
    if source == "rekrute":
        return discover_rekrute_links(page_html)
    if source == "marocannonces":
        return discover_marocannonces_links(page_html)
    raise ScrapeError("unsupported_source")


# ---------------------------------------------------------------------------
# Raw-offer persistence (gitignored runtime data)
# ---------------------------------------------------------------------------


def _slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return slug[:60] or "offer"


def save_raw_offer(
    raw_dir: Path, stem: str, text: str, *, source: str, source_url: str = ""
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{_slug(stem)}.txt"
    if path.exists() and path.read_text(encoding="utf-8", errors="ignore") == text:
        return path
    header = (
        f"Source: {source}\nSource-URL: {source_url}\n"
        f"Fetched-At: {datetime.now(UTC).isoformat()}\n\n"
    )
    tmp = path.with_suffix(".txt.tmp")
    tmp.write_text(header + text.strip() + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def raw_stem_for_url(url: str) -> str:
    host = (urlsplit(url).hostname or "offer").lower()
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
    return f"{host}-{digest}"


def check_offer_text(text: str) -> None:
    if len(text.strip()) < _MIN_TEXT_CHARS:
        raise ScrapeError("text_too_short")


# ---------------------------------------------------------------------------
# Import plumbing shared by both CLI commands
# ---------------------------------------------------------------------------


def import_one_offer(importer: Callable, text: str, report: ScrapeReport) -> bool:
    """Import one text; count outcome. Returns True if stored or duplicate."""
    try:
        check_offer_text(text)
    except ScrapeError as exc:
        report.failed += 1
        report.count_error(exc.code)
        logger.warning("offer_import_failed reason=%s", exc.code)
        return False
    try:
        outcome = importer(text)
    except Exception as exc:  # one bad ad never stops a batch
        report.failed += 1
        report.count_error("parse_failed")
        logger.error(
            "offer_import_failed class=%s", type(exc).__name__
        )
        return False
    if getattr(outcome, "duplicate", False):
        report.duplicate += 1
    else:
        report.imported += 1
    return True


def polite_fetch(fetcher, url: str, *, sleeper: Callable, delay: float, state: dict) -> FetchedPage:
    """Fetch with ``delay`` seconds before every request but the first."""
    if state.get("started"):
        sleeper(delay)
    state["started"] = True
    return fetcher.fetch(url)
