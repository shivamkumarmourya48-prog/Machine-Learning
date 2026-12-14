"""Optional browser integration check. Run after train.py."""
import os
import pandas as pd
from playwright.sync_api import sync_playwright
from train import ROOT, evaluate


def test_dashboard():
    rows = pd.read_csv(ROOT / 'predictions.csv', float_precision='round_trip')
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=os.getenv("CHROME_PATH"))
        page = browser.new_page(viewport={"width": 1280, "height": 980})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto((ROOT / "Dashboard.html").as_uri())
        for step in [0, 20, 35, 50, 80, 100]:
            page.locator("#threshold").fill(str(step))
            for key in ["linear", "forest"]:
                page.select_option("#model", key)
                expected = evaluate(rows.is_eight, rows[key], step / 100)
                actual = page.evaluate("current." + key)
                for metric, value in expected.items():
                    assert abs(actual[metric] - value) < 1e-10
                assert sum(map(int, page.locator("#matrix strong").all_text_contents())) == len(rows)
        page.click("#reset")
        page.click("#next")
        assert page.locator("canvas").count() == 8
        page.click("#prev")
        page.check("#normalize")
        assert page.locator("#matrix strong").first.inner_text() == "100.0%"
        page.locator("#matrix button").nth(1).click()
        assert page.locator("canvas").count() == 0
        page.click("#zoom")
        page.click("#cards")
        assert page.is_visible("#documentation")
        page.click("#performance")
        with page.expect_download() as download:
            page.click("#download")
        assert len(pd.read_csv(download.value.path())) == 2
        page.click("#reset")
        for width in [1280, 390]:
            page.set_viewport_size({"width": width, "height": 950})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            if os.getenv("CAPTURE"):
                page.screenshot(path=f"../screen{width}.png", full_page=True)
        assert not errors, errors
        browser.close()
    print("Dashboard checks passed")


if __name__ == "__main__":
    test_dashboard()
