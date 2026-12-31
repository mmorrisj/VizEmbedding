"""Open the built site in a real browser. See "Tests" in README.md for how to run this."""
import functools
import http.server
import os
import threading
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

SITE = Path(os.environ.get("SITE", "_site"))
MAPS = {"/": "python", "/news/": "election"}  # each map with a search that must find something
SCREENS = {"desktop": {"width": 1280, "height": 800}, "phone": {"width": 390, "height": 664}}
SOFTWARE_3D = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]  # CI has no graphics card
CUT_OFF_LABELS = """() => [...document.querySelectorAll('#labels span:not(.g)')]
    .filter((label) => label.style.display !== 'none')
    .filter((label) => { const box = label.getBoundingClientRect(); return box.left < 0 || box.right > innerWidth; })
    .map((label) => label.textContent)"""


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="session")
def address():
    assert (SITE / "index.html").is_file(), f"no built site in {SITE}"
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=SITE))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=SOFTWARE_3D)
        yield browser
        browser.close()


@pytest.fixture(params=SCREENS)
def page(browser, address, request):
    """A page that fails its test if anything went wrong in it, including files that didn't load."""
    context = browser.new_context(base_url=address, viewport=SCREENS[request.param], reduced_motion="reduce")
    page = context.new_page()
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda message: message.type == "error" and problems.append(message.text))
    page.on("requestfailed", lambda failed: problems.append(f"{failed.url}: {failed.failure}"))
    yield page
    context.close()
    assert not problems


@pytest.mark.parametrize("path", MAPS)
def test_map_shows_labels_that_fit_the_screen(page, path):
    page.goto(path)
    expect(page.locator("#legend button").first).to_be_visible()
    expect(page.locator("#labels .w").first).to_be_visible()
    assert page.evaluate(CUT_OFF_LABELS) == []


@pytest.mark.parametrize("path, words", MAPS.items())
def test_search_finds_something_to_select(page, path, words):
    page.goto(path)
    expect(page.locator("#legend button").first).to_be_visible()
    page.fill("#q", words)
    page.locator("#matches button").first.click()
    expect(page.locator("#sel h2")).to_contain_text(words, ignore_case=True)
    expect(page.locator("#sel .nb")).to_have_count(8)
    page.wait_for_timeout(1500)  # the camera flies to the selected point
    assert page.evaluate(CUT_OFF_LABELS) == []


def test_every_lesson_opens(page):
    page.goto("/lessons/")
    expect(page.locator("nav button")).to_have_count(5)
    for number in range(1, 6):
        page.locator("nav button").nth(number - 1).click()
        expect(page.locator("h1")).to_contain_text(f"{number}. ")
        expect(page.locator("#labels span").first).to_be_visible()
