#!/usr/bin/env python3
"""
Capture screenshots of the Streamlit app at http://localhost:8501.

Requirements:
- Python in your project venv
- Playwright: `pip install playwright`
- Install browsers: `python -m playwright install chromium`

Usage (from repo root, using your venv):
    .\.venv\Scripts\python.exe artifacts\capture_screenshots.py

The script will save images to `artifacts/screenshots/`.
"""
from playwright.sync_api import sync_playwright
import os
import sys
import time

OUT_DIR = os.path.join("artifacts", "screenshots")
URL = "http://localhost:8501"

os.makedirs(OUT_DIR, exist_ok=True)

def main():
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            print("Opening", URL)
            page.goto(URL, wait_until="networkidle", timeout=30000)
            time.sleep(1)

            print("Capturing landing (full page)...")
            page.screenshot(path=os.path.join(OUT_DIR, "landing.png"), full_page=True)

            # Scroll to several vertical positions and capture viewport screenshots
            positions = [600, 1200, 1800, 2400, 3000, 3600]
            names = ["pie", "bar", "confusion", "prediction", "analyze", "training"]

            for y, name in zip(positions, names):
                print(f"Scrolling to y={y} and capturing {name}.png")
                page.evaluate(f"window.scrollTo(0, {y})")
                page.wait_for_timeout(800)
                page.screenshot(path=os.path.join(OUT_DIR, f"{name}.png"), full_page=False)

            browser.close()
            print("Screenshots saved to:", OUT_DIR)
    except Exception as e:
        print("Error while taking screenshots:", e)
        print("- Is Streamlit running at:", URL)
        print("- Install Playwright: pip install playwright")
        print("- Then install browsers: python -m playwright install chromium")
        sys.exit(1)

if __name__ == '__main__':
    main()
