import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

program = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=program, headless=True)
    page = browser.new_page()
    page.goto(
        "https://ai.meta.com/datasets/egoobjects-downloads/",
        wait_until="domcontentloaded",
        timeout=50000,
    )
    page.get_by_text("ego_objects_challenge_train.json", exact=True).wait_for(
        timeout=45000
    )
    anchors = page.locator("a").evaluate_all(
        "items=>items.map(a=>[a.innerText,a.href])"
    )
    visible = {k: v for k, v in anchors if k.endswith((".json", ".zip"))}
    print("links", list(visible))
    Path("links.json").write_text(json.dumps(visible))
    browser.close()
