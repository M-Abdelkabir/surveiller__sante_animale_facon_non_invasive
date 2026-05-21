#!/usr/bin/env python3
"""Capture des écrans SheepWatch pour la présentation (app sur http://localhost:5003)."""
import time
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    raise SystemExit("Installer playwright: pip install playwright && playwright install chromium")

BASE = "http://localhost:5003"
OUT = Path(__file__).resolve().parent / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)


def wait_app(page, url: str, timeout_ms: int = 120_000):
    page.goto(url, wait_until="networkidle", timeout=timeout_ms)
    time.sleep(8)


def shot(page, name: str, full_page: bool = True):
    path = OUT / name
    page.screenshot(path=str(path), full_page=full_page)
    print(f"OK {path}")


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 900})

        wait_app(page, f"{BASE}/")
        shot(page, "01_dashboard_live.png")

        wait_app(page, f"{BASE}/precision")
        shot(page, "02_precision_accueil.png")

        try:
            page.click("text=Lancer", timeout=5000)
        except Exception:
            page.click("button:has-text('Analyse')", timeout=5000)
        time.sleep(25)
        shot(page, "03_precision_analyse_en_cours.png")

        time.sleep(40)
        shot(page, "04_precision_resultats.png")

        browser.close()


if __name__ == "__main__":
    main()
