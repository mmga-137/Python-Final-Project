"""Optional browser checks. Start python -m web.workbench first, then use the same --port."""
import argparse
from contextlib import ExitStack
import socket

from playwright.sync_api import expect, sync_playwright


def check(context, url):
    page = context.new_page()
    errors, posts = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: posts.append(request.url) if request.method == "POST" else None)
    cards = page.locator("#search-output .tile")
    weight = page.locator("#weight")
    page.goto(url)
    page.set_default_timeout(6000)
    gallery = page.request.get(url + "/api/gallery").json()
    total = len(gallery)
    assert total in (10, 500)
    expanded = total == 500
    page_size = min(12, total)
    with_reference = min(12, total - 1)
    pictures = page.locator("#find-output .tile")
    expect(pictures).to_have_count(page_size)
    assert page.evaluate("typeof window.Motion?.animate === 'function'")
    page.get_by_role("button", name="紧凑视图").click()
    expect(pictures.first.locator(".tile-info")).to_be_hidden()
    pictures.first.locator(".preview").click()
    expect(page.locator(".photo-frame img")).to_have_attribute("src", "/images/" + pictures.first.get_attribute("data-id"))
    page.keyboard.press("ArrowRight")
    expect(page.locator(".photo-frame img")).to_have_attribute("src", "/images/" + pictures.nth(1).get_attribute("data-id"))
    page.keyboard.press("ArrowLeft")
    page.keyboard.press("Escape")
    page.get_by_role("button", name="详细视图").click()
    expect(pictures.first.locator(".tile-info")).to_be_visible()
    if expanded:
        assert sum(row["category"] == "汽车" for row in gallery) == 120
        ids = pictures.evaluate_all("items => items.map(c => +c.dataset.id)")
        assert len(set(ids)) == 12 and all(gallery[i-1]["category"] == "汽车" for i in ids)
        page.select_option("#find-pages select", "41")
        expect(pictures).to_have_count(8)
        expect(pictures.first.locator(".rank")).to_have_text("#493")
        for example, category in [("a pizza", "美食"), ("a beach", "海边"), ("a blue car", "汽车")]:
            with page.expect_response(url + "/api/search") as resp:
                page.get_by_role("button", name=example, exact=True).click()
            expected = sorted(resp.value.json()["candidates"], key=lambda row: -row["text"])
            expect(pictures.first).to_have_attribute("data-id", str(expected[0]["id"]))
            assert all(gallery[row["id"]-1]["category"] == category for row in expected[:12])
    else:
        expect(pictures.first).to_have_attribute("data-id", "7")
    expect(weight).to_be_hidden()
    first = pictures.first.get_attribute("data-id")
    pictures.first.locator(".link").first.click()
    expect(page.locator(".matches article").first).to_have_attribute("data-id", first)
    expect(weight).to_be_hidden()
    if expanded:
        page.click("#browse")
        page.select_option(".filters select", "汽车")
        expect(page.locator("#drawer .pager select option")).to_have_count(10)
        page.fill(".filters input", "72")
        page.click('.picker [data-id="72"]')
        expect(page.locator(".matches article").first).to_have_attribute("data-id", "72")
        page.select_option("#captions-pages select", "49")
        expect(page.locator(".matches .score").last).to_contain_text("#500")
    for number in range(1, 11):
        with page.expect_response(url + "/api/captions") as resp:
            page.click(f'#photos [data-id="{number}"]')
        matches = resp.value.json()["matches"]
        assert len(matches) == total
        expect(page.locator(".matches article").first).to_have_attribute("data-id", str(matches[0]["id"]))
        if not expanded:
            assert matches[0]["id"] == number
    page.click("#recent")
    page.once("dialog", lambda dialog: dialog.accept())
    page.click(".clear")
    page.click("#dismiss")
    posts.clear()
    with page.expect_response(url + "/api/search") as initial:
        page.click('[data-mode="search"]')
    expect(cards).to_have_count(with_reference)
    expect(weight).to_be_visible()
    candidates = initial.value.json()["candidates"]
    assert len(candidates) == total - 1 and all(row["id"] != (72 if expanded else 3) for row in candidates)
    if expanded:
        page.select_option("#search-pages select", "41")
        expect(cards).to_have_count(7)
    for percent in (0, 25, 50, 75, 100):
        weight.fill(str(percent))
        expected = sorted(candidates, key=lambda row: -(
            row["text"] * (100 - percent) + row["image"] * percent))
        assert cards.evaluate_all("items => items.map(c => +c.dataset.id)") == [
            row["id"] for row in expected[:with_reference]]
        if percent == 75:
            replay_id = str(expected[0]["id"])
    assert len(posts) == 1, "Changing weight must not re-encode the query"

    other = context.new_page()
    other.emulate_media(reduced_motion="reduce")
    other.set_viewport_size({"width": 390, "height": 844})
    other.on("pageerror", lambda error: errors.append(str(error)))
    other.goto(url)
    expect(other.locator("#find-output .tile")).to_have_count(page_size)
    expect(other.locator("#find-panel canvas, #motion")).to_have_count(0)
    other.click("#favorites")
    cards.first.locator(".save").click()
    expect(other.locator(".saved-grid .tile")).to_have_count(1)
    other.click(".saved-grid .save")
    expect(page.locator("#count")).to_have_text("0")
    other.click("#dismiss")
    other.click("#recent")
    weight.fill("75")
    expect(other.locator(".history-item")).to_have_count(1)
    expect(other.locator(".history-item")).to_contain_text("75%")
    other.click(".history-item")
    expect(other.locator("#weight")).to_have_value("75")
    expect(other.locator("#search-output .tile").first).to_have_attribute("data-id", replay_id)
    assert other.evaluate("document.documentElement.scrollWidth <= innerWidth")

    page.click("#remove")
    expect(cards).to_have_count(page_size)
    expect(weight).to_be_hidden()
    page.fill("#query", "")
    page.click("#choose")
    page.locator(".picker button").nth(6).click()
    expect(cards).to_have_count(with_reference)
    expect(weight).to_have_value("100")
    expect(weight).to_be_hidden()
    page.click("#recent")
    page.once("dialog", lambda dialog: dialog.accept())
    page.click(".clear")
    page.reload()
    expect(pictures).to_have_count(page_size)
    page.click("#recent")
    expect(page.locator(".history-item")).to_have_count(0)
    for data in ({}, {"query": " "}, {"reference": True}, {"reference": total+1}, {"query": "x" * 301}):
        assert page.request.post(url + "/api/search", data=data).status == 400
    assert not errors, errors
    print(f"PASS: {total} pairs, rankings, captions, bookmarks and history, single inputs, invalid requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            # An isolated context keeps the user's real bookmarks and history intact.
            # An idle preconnection must not block the homepage or the search API.
            with ExitStack() as pending:
                for _ in range(3):
                    pending.enter_context(socket.create_connection(("127.0.0.1", args.port), timeout=3))
                check(browser.new_context(), f"http://127.0.0.1:{args.port}")
        finally:
            browser.close()
