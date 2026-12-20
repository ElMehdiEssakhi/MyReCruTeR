"""Offer web import: fake fetcher/transport, no network, no database."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from app.cli import cmd_import_offer, cmd_scrape_offers
from app.config import Settings
from app.services.offer_scrape import (
    FetchedPage,
    PinnedHttpsFetcher,
    ScrapeError,
    discover_marocannonces_links,
    discover_rekrute_links,
    extract_offer_text,
    marocannonces_listing_url,
    save_raw_offer,
    validate_offer_url,
)

MAROCANNONCES_LISTING_HTML = """
<html><body>
  <a href="categorie/309/Offres-emploi/annonce/10511713/Responsable-Import-Export.html">A</a>
  <a href="/categorie/309/Offres-emploi/annonce/10511713/Responsable-Import-Export.html">A again</a>
  <a href="categorie/309/Offres-emploi/annonce/10506012/Livreur.html">B (relative, no leading slash)</a>
  <a href="categorie/310/Emploi/Demandes-demploi.html">Not an offer</a>
</body></html>
"""

LISTING_HTML = """
<html><body>
  <a href="/fr/offre-emploi-developpeur-111.html?#matching4K">Dev</a>
  <a href="/fr/offre-emploi-developpeur-111.html">Dev again</a>
  <a href="/fr/offre-emploi-comptable-222.html">Comptable</a>
  <a href="/fr/offres.html">Listing (not an offer)</a>
</body></html>
"""

DETAIL_HTML = """
<html><head><title>Offre d'emploi Developpeur - ACME</title>
<script>var tracker = "SECRET_SCRIPT";</script></head>
<body>
<header><nav><ul><li>Offres d'emploi</li><li>Conseils Carriere</li></ul></nav></header>
<div id="BlocTitreAnnonce">
  <p>Developpeur Python - Casablanca</p>
  <p><b>ACME</b> | Secteur : Informatique</p>
  <p>Publiee le 19/12/26</p>
  <p>Casablanca et region - Maroc</p>
  <a>J'aime</a> <a>Suivre l'entreprise</a>
  <a>Voir toutes les annonces du client</a>
</div>
<main class="jo-colMain">
  <div>
    <h3>ENTREPRISE :</h3>
    <p>ACME recrute un developpeur Python pour son equipe data.</p>
    <p>Missions : construire des API FastAPI et des pipelines PostgreSQL.</p>
    <p>Profil recherche : Python, FastAPI, PostgreSQL. Experience 2 a 3 ans.</p>
    <p>Contrat CDI. Teletravail hybride a Casablanca.</p>
  </div>
  <div>
    <p>PROFIL RECHERCHE</p>
    <p>Niveau d'etude Bac +5. Experience Intermediaire (3 a 5 ans). Contrat CDI.</p>
  </div>
  <p>Offres similaires</p>
  <p>Unrelated similar job that must be cut</p>
</main>
<aside><p>Publicite sidebar</p></aside>
<footer>
  <p>Navigation rapide</p>
  <p>Copyright 2026 Example. All rights reserved.</p>
</footer>
</body></html>
"""


def make_settings(root: Path) -> Settings:
    return Settings(
        inbox_dir=root / "inbox",
        processed_dir=root / "processed",
        failed_dir=root / "failed",
        offers_raw_dir=root / "offers_raw",
        scrape_delay_seconds=2.0,
        scrape_timeout_seconds=5.0,
        scrape_max_bytes=1024 * 1024,
    )


class FakeFetcher:
    def __init__(self, pages: dict[str, str], *, fail_urls: set[str] | None = None):
        self.pages = dict(pages)
        self.fail_urls = fail_urls or set()
        self.calls: list[str] = []

    def fetch(self, url: str) -> FetchedPage:
        self.calls.append(url)
        if url in self.fail_urls:
            raise ScrapeError("http_status_403")
        if url not in self.pages:
            raise ScrapeError("http_status_404")
        return FetchedPage(url=url, text=self.pages[url], content_type="text/html")


def fake_importer(*, duplicate_texts: set[str] | None = None):
    seen: list[str] = []

    def import_one(text: str):
        seen.append(text)
        return SimpleNamespace(
            duplicate=text in (duplicate_texts or set()), offer=SimpleNamespace(id="x")
        )

    import_one.seen = seen  # type: ignore[attr-defined]
    return import_one


class UrlValidationTests(unittest.TestCase):
    def test_http_rejected(self) -> None:
        with self.assertRaises(ScrapeError) as ctx:
            validate_offer_url("http://www.rekrute.com/fr/offres.html")
        self.assertEqual(ctx.exception.code, "url_not_https")

    def test_unknown_host_rejected(self) -> None:
        with self.assertRaises(ScrapeError) as ctx:
            validate_offer_url("https://evil.example.com/job")
        self.assertEqual(ctx.exception.code, "url_host_not_allowed")

    def test_nonstandard_port_rejected(self) -> None:
        with self.assertRaises(ScrapeError) as ctx:
            validate_offer_url("https://www.rekrute.com:8443/fr/offres.html")
        self.assertEqual(ctx.exception.code, "url_port_not_allowed")

    def test_userinfo_rejected(self) -> None:
        with self.assertRaises(ScrapeError) as ctx:
            validate_offer_url("https://user:pw@www.rekrute.com/fr/offres.html")
        self.assertEqual(ctx.exception.code, "url_userinfo_not_allowed")

    def test_allowlisted_hosts_pass(self) -> None:
        for url in (
            "https://www.rekrute.com/fr/offre-emploi-x-1.html",
            "https://stagiaires.ma/offres/x",
            "https://www.linkedin.com/jobs/view/123",
        ):
            validate_offer_url(url)


def _resolver(ip: str):
    def resolve(host, port, **kwargs):
        return [(2, 1, 6, "", (ip, port))]

    return resolve


class PinnedFetcherTests(unittest.TestCase):
    def test_private_ip_blocked_before_connect(self) -> None:
        fetcher = PinnedHttpsFetcher(resolver=_resolver("127.0.0.1"))
        with self.assertRaises(ScrapeError) as ctx:
            fetcher.fetch("https://www.rekrute.com/fr/offres.html")
        self.assertEqual(ctx.exception.code, "private_ip_blocked")

    def test_link_local_ip_blocked(self) -> None:
        fetcher = PinnedHttpsFetcher(resolver=_resolver("169.254.169.254"))
        with self.assertRaises(ScrapeError) as ctx:
            fetcher.fetch("https://www.rekrute.com/fr/offres.html")
        self.assertEqual(ctx.exception.code, "private_ip_blocked")

    def test_redirect_revalidated_and_followed(self) -> None:
        calls: list[tuple[str, str]] = []

        def transport(ip, host, target):
            calls.append((host, target))
            if target.startswith("/fr/offres.html"):
                return 302, {"location": "/fr/offre-emploi-x-1.html"}, b""
            return 200, {"content-type": "text/html; charset=utf-8"}, b"<p>Offre</p>"

        fetcher = PinnedHttpsFetcher(
            resolver=_resolver("93.184.216.34"), transport=transport
        )
        page = fetcher.fetch("https://www.rekrute.com/fr/offres.html?p=1")
        self.assertEqual(page.url, "https://www.rekrute.com/fr/offre-emploi-x-1.html")
        self.assertIn("Offre", page.text)
        self.assertEqual(len(calls), 2)

    def test_redirect_to_disallowed_host_rejected(self) -> None:
        def transport(ip, host, target):
            return 302, {"location": "https://evil.example.com/x"}, b""

        fetcher = PinnedHttpsFetcher(
            resolver=_resolver("93.184.216.34"), transport=transport
        )
        with self.assertRaises(ScrapeError) as ctx:
            fetcher.fetch("https://www.rekrute.com/fr/offres.html")
        self.assertEqual(ctx.exception.code, "url_host_not_allowed")

    def test_too_many_redirects(self) -> None:
        def transport(ip, host, target):
            return 302, {"location": "/loop"}, b""

        fetcher = PinnedHttpsFetcher(
            resolver=_resolver("93.184.216.34"), transport=transport, max_redirects=2
        )
        with self.assertRaises(ScrapeError) as ctx:
            fetcher.fetch("https://www.rekrute.com/loop")
        self.assertEqual(ctx.exception.code, "too_many_redirects")

    def test_oversize_body_rejected(self) -> None:
        def transport(ip, host, target):
            return 200, {"content-type": "text/html"}, b"x" * 100

        fetcher = PinnedHttpsFetcher(
            resolver=_resolver("93.184.216.34"), transport=transport, max_bytes=10
        )
        with self.assertRaises(ScrapeError) as ctx:
            fetcher.fetch("https://www.rekrute.com/fr/offres.html")
        self.assertEqual(ctx.exception.code, "too_large")


class ExtractionTests(unittest.TestCase):
    def test_title_and_main_kept_chrome_stripped(self) -> None:
        text = extract_offer_text(DETAIL_HTML)
        self.assertIn("Developpeur Python - Casablanca", text)
        self.assertIn("ACME", text)
        self.assertIn("ENTREPRISE", text)
        self.assertIn("PROFIL RECHERCHE", text)
        self.assertNotIn("SECRET_SCRIPT", text)
        self.assertNotIn("Conseils Carriere", text)
        self.assertNotIn("Publicite sidebar", text)
        self.assertNotIn("Navigation rapide", text)
        self.assertNotIn("Copyright", text)
        self.assertNotIn("Unrelated similar job", text)
        self.assertNotIn("Voir toutes les annonces du client", text)

    def test_marocannonces_header_chrome_stripped(self) -> None:
        page = """
        <html><head><title>Agent commercial | Casablanca | Offres emploi | MarocAnnonces.com</title></head>
        <body>
          <ul><li>Mes Favoris</li><li>Connexion</li><li>Inscription</li><li>FAQ</li></ul>
          <p>Maroc Annonces.com</p><p>Emploi</p><p>Auto-moto</p>
          <p>Emploi</p><p>&gt;</p><p>Offres emploi</p>
          <p>Agent commercial</p><p>Casablanca</p>
          <p>Publiee le: 19 Dec-23:53</p><p>Vue: 10</p><p>Annonce N&deg;: 123</p>
          <p>Nous recrutons un agent commercial CDI a Casablanca.</p>
          <p>Contrat : CDI. Entreprise : ACME. Ville : Casablanca.</p>
        </body></html>
        """
        text = extract_offer_text(page)
        self.assertNotIn("Mes Favoris", text)
        self.assertNotIn("MarocAnnonces.com", text)
        self.assertNotIn("Connexion", text)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        self.assertEqual(lines[0], "Agent commercial")

    def test_profil_card_outside_main_is_captured(self) -> None:
        # Rekrute puts PROFIL RECHERCHE in a sidebar card outside <main>;
        # contract/experience/degree must still reach the parser.
        page = """
        <html><body>
          <div id="BlocTitreAnnonce"><p>Comptable - Casablanca</p><p>ACME</p></div>
          <main><p>Missions de comptable fournisseur.</p></main>
          <aside><div class="jo-card" id="BloccoupdoeilDetail">
            <div>PROFIL RECHERCHE</div>
            <div>Experience Intermediaire (3 a 5 ans)</div>
            <div>Contrat CDI</div>
            <div>Niveau d'etude Bac +3 minimum</div>
          </div></aside>
        </body></html>
        """
        text = extract_offer_text(page)
        self.assertIn("PROFIL RECHERCHE", text)
        self.assertIn("Contrat CDI", text)
        self.assertIn("Bac +3", text)

    def test_marocannonces_footer_is_cut(self) -> None:
        page = """
        <html><body><p>Agent hammam</p><p>Agadir</p>
        <p>Nous recrutons un agent hammam a Agadir.</p>
        <p>Offres emploi par ville</p><p>Casablanca</p><p>Marrakech</p>
        <p>VOULEZ-VOUS LES REJOINDRE ?</p>
        <p>© 2000 - 2026 MarocAnnonces.com, Tous droits reserves</p>
        </body></html>
        """
        text = extract_offer_text(page)
        self.assertIn("agent hammam a Agadir", text)
        self.assertNotIn("Marrakech", text)
        self.assertNotIn("Rabat", text)

    def test_discover_links_dedupes_and_extracts_id(self) -> None:
        links = discover_rekrute_links(LISTING_HTML)
        self.assertEqual(
            [link.url for link in links],
            [
                "https://www.rekrute.com/fr/offre-emploi-developpeur-111.html",
                "https://www.rekrute.com/fr/offre-emploi-comptable-222.html",
            ],
        )
        self.assertEqual([link.external_id for link in links], ["111", "222"])

    def test_save_raw_offer_writes_header(self) -> None:
        with TemporaryDirectory() as tmp:
            path = save_raw_offer(
                Path(tmp) / "offers_raw",
                "rekrute-111",
                "Offer body text here",
                source="rekrute",
                source_url="https://www.rekrute.com/x-111.html",
            )
            content = path.read_text(encoding="utf-8")
            self.assertIn("Source: rekrute", content)
            self.assertIn("Source-URL: https://www.rekrute.com/x-111.html", content)
            self.assertIn("Offer body text here", content)


class ScrapeCommandTests(unittest.TestCase):
    def _run(self, fn, **kwargs):
        out = io.StringIO()
        with redirect_stdout(out):
            code = fn(**kwargs)
        return code, out.getvalue()

    def test_dry_run_lists_without_importing(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            listing_url = "https://www.rekrute.com/fr/offres.html?s=2&o=1&p=1"
            fetcher = FakeFetcher({listing_url: LISTING_HTML})
            importer = fake_importer()
            code, out = self._run(
                cmd_scrape_offers,
                source="rekrute",
                pages=1,
                limit=20,
                dry_run=True,
                settings=settings,
                fetcher=fetcher,
                importer=importer,
                sleeper=lambda s: None,
            )
            self.assertEqual(code, 0)
            self.assertIn("discovered=2", out)
            self.assertEqual(importer.seen, [])
            self.assertFalse(settings.offers_raw_dir.exists())

    def test_scrape_imports_with_delay_and_summary(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            listing_url = "https://www.rekrute.com/fr/offres.html?s=2&o=1&p=1"
            dev_url = "https://www.rekrute.com/fr/offre-emploi-developpeur-111.html"
            compta_url = "https://www.rekrute.com/fr/offre-emploi-comptable-222.html"
            fetcher = FakeFetcher(
                {listing_url: LISTING_HTML, dev_url: DETAIL_HTML},
                fail_urls={compta_url},
            )
            delays: list[float] = []
            importer = fake_importer()
            code, out = self._run(
                cmd_scrape_offers,
                source="rekrute",
                pages=1,
                limit=20,
                dry_run=False,
                settings=settings,
                fetcher=fetcher,
                importer=importer,
                sleeper=delays.append,
            )
            self.assertEqual(code, 1)  # one detail failed
            self.assertIn("imported=1", out)
            self.assertIn("failed=1", out)
            self.assertEqual(len(importer.seen), 1)
            self.assertIn("Developpeur Python", importer.seen[0])
            # Delay slept between requests (listing -> detail -> detail).
            self.assertEqual(delays, [2.0, 2.0])
            raw_files = sorted(p.name for p in settings.offers_raw_dir.glob("*.txt"))
            self.assertEqual(raw_files, ["rekrute-111.txt"])

    def test_marocannonces_discovery_and_dry_run(self) -> None:
        links = discover_marocannonces_links(MAROCANNONCES_LISTING_HTML)
        self.assertEqual(
            [(link.external_id, link.url) for link in links],
            [
                (
                    "10511713",
                    "https://www.marocannonces.com/categorie/309/Offres-emploi/annonce/10511713/Responsable-Import-Export.html",
                ),
                (
                    "10506012",
                    "https://www.marocannonces.com/categorie/309/Offres-emploi/annonce/10506012/Livreur.html",
                ),
            ],
        )
        self.assertEqual(
            marocannonces_listing_url(1),
            "https://www.marocannonces.com/categorie/309/Emploi/Offres-emploi.html",
        )
        self.assertTrue(marocannonces_listing_url(3).endswith("/3.html"))
        validate_offer_url(links[0].url)

        with TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            fetcher = FakeFetcher(
                {marocannonces_listing_url(1): MAROCANNONCES_LISTING_HTML}
            )
            importer = fake_importer()
            code, out = self._run(
                cmd_scrape_offers,
                source="marocannonces",
                pages=1,
                limit=20,
                dry_run=True,
                settings=settings,
                fetcher=fetcher,
                importer=importer,
                sleeper=lambda s: None,
            )
            self.assertEqual(code, 0)
            self.assertIn("source=marocannonces", out)
            self.assertIn("discovered=2", out)
            self.assertEqual(importer.seen, [])

    def test_delay_below_two_seconds_rejected(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            code, out = self._run(
                cmd_scrape_offers,
                source="rekrute",
                delay_seconds=0.5,
                settings=settings,
                fetcher=FakeFetcher({}),
                importer=fake_importer(),
                sleeper=lambda s: None,
            )
            self.assertEqual(code, 2)
            self.assertIn("at least 2 seconds", out)


class ImportOfferCommandTests(unittest.TestCase):
    def _run(self, fn, **kwargs):
        out = io.StringIO()
        with redirect_stdout(out):
            code = fn(**kwargs)
        return code, out.getvalue()

    def test_text_import(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            importer = fake_importer()
            text = "Developpeur Python H/F a Casablanca. " * 5
            code, out = self._run(
                cmd_import_offer,
                settings=settings,
                importer=importer,
                text=text,
                source="linkedin",
            )
            self.assertEqual(code, 0)
            self.assertIn("imported=1", out)
            self.assertEqual(importer.seen, [text])

    def test_duplicate_counted(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            text = "Developpeur Python H/F a Casablanca. " * 5
            importer = fake_importer(duplicate_texts={text})
            code, out = self._run(
                cmd_import_offer,
                settings=settings,
                importer=importer,
                text=text,
            )
            self.assertEqual(code, 0)
            self.assertIn("duplicate=1", out)

    def test_too_short_text_failed(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            importer = fake_importer()
            code, out = self._run(
                cmd_import_offer,
                settings=settings,
                importer=importer,
                text="short",
            )
            self.assertEqual(code, 1)
            self.assertIn("text_too_short", out)
            self.assertEqual(importer.seen, [])

    def test_missing_text_file_failed(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            code, out = self._run(
                cmd_import_offer,
                settings=settings,
                importer=fake_importer(),
                text_file=str(Path(tmp) / "nope.txt"),
            )
            self.assertEqual(code, 1)
            self.assertIn("text_file_unreadable", out)

    def test_url_import_saves_raw_and_imports(self) -> None:
        with TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            url = "https://www.rekrute.com/fr/offre-emploi-developpeur-111.html"
            fetcher = FakeFetcher({url: DETAIL_HTML})
            importer = fake_importer()
            code, out = self._run(
                cmd_import_offer,
                settings=settings,
                importer=importer,
                fetcher=fetcher,
                url=url,
            )
            self.assertEqual(code, 0)
            self.assertIn("imported=1", out)
            self.assertIn("source=rekrute", out)
            self.assertEqual(len(importer.seen), 1)
            self.assertTrue(list(settings.offers_raw_dir.glob("*.txt")))


if __name__ == "__main__":
    unittest.main()
