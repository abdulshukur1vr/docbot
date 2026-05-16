import requests
from playwright.sync_api import sync_playwright

def smart_fetch_page(url, storage_path="auth.json"):
    try:
        res = requests.get(url, timeout=10)
        res.raise_for_status()

        if len(res.text) < 1000:
            raise ValueError("Too small")

        return res.text

    except:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(storage_state=storage_path)
            page = context.new_page()

            page.goto(url)
            page.wait_for_load_state("networkidle")

            html = page.content()
            browser.close()
            return html
