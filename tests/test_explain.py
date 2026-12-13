"""The "How it works" page: served by the app, built from result files, complete without the dataset."""
import json
import re
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from iris import camera as cam
from iris import explain
from iris.app import Engine, create_app
from iris.io import write_image

PAGE = explain.OUT_DIR


def committed_data() -> dict:
    text = explain.DATA_JS.read_text(encoding="utf-8").strip()
    assert text.startswith(explain.PREFIX)
    return json.loads(text[len(explain.PREFIX):].rstrip(";"))


def test_app_serves_the_page_and_links_it(tmp_path):
    client = TestClient(create_app(Engine(tmp_path / "db", camera=0, open_source=lambda i: None,
                                          make_pipeline=lambda db: None), start_engine=False))
    page = client.get("/explain/")
    assert page.status_code == 200 and "Iris recognition, explained" in page.text
    for asset in ("explain.css", "explain.js", "data.js", "fonts/figtree-latin.woff2"):
        assert client.get(f"/explain/{asset}").status_code == 200
    assert 'href="/explain/"' in client.get("/").text


def test_page_works_from_a_fresh_clone():
    """Everything the page loads is in the repo, by relative path: no CDN, no results folder."""
    html = (PAGE / "index.html").read_text(encoding="utf-8")
    js = (PAGE / "explain.js").read_text(encoding="utf-8")
    css = (PAGE / "explain.css").read_text(encoding="utf-8")
    assert "http://" not in css and "https://" not in css
    for ref in re.findall(r'(?:src|href)="([^"#:]+)"', html) + re.findall(r'url\("([^"]+)"\)', css):
        if ref != "/":
            assert (PAGE / ref).exists(), ref
    data = committed_data()
    for key in ("casia", "simulation", "webcam", "pictures", "macro", "filter"):
        assert key in data, key
    for ref in re.findall(r'"(img/[^"]+)"', json.dumps(data)) + re.findall(r'"(img/[^"]+)"', js):
        assert (PAGE / ref).exists(), ref


def test_page_shows_no_casia_image_and_credits_its_stock_photos():
    credits = json.loads((PAGE / "img" / "stock" / "credits.json").read_text(encoding="utf-8"))
    files = {c["file"] for c in credits}
    assert {p.relative_to(PAGE).as_posix() for p in (PAGE / "img" / "stock").glob("*") if p.suffix != ".json"} <= files
    html = (PAGE / "index.html").read_text(encoding="utf-8")
    for c in credits:
        assert c["page"] in html


def test_build_without_results_keeps_working(tmp_path, monkeypatch):
    """A fresh clone has no results/ and no captures/: the build still writes a usable data file."""
    monkeypatch.setattr(explain, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(explain, "EVAL", tmp_path / "results" / "eval")
    monkeypatch.setattr(explain, "DATA_JS", tmp_path / "data.js")
    monkeypatch.setattr(explain, "webcam_iris_radii", lambda: [])
    data = explain.build(with_pictures=False)
    assert "casia" not in data and "webcam" not in data
    assert data["filter"]["wavelength"] > 0 and data["strip_cols"] == 512
    assert explain.load_existing(tmp_path / "data.js")["matching"]["votes"] == 3


def test_curve_summary_matches_the_rates():
    from iris.evaluate import curve_summary
    rng = np.random.default_rng(0)
    g, i = rng.normal(0.3, 0.03, 500), rng.normal(0.48, 0.02, 5000)
    c = curve_summary(g, i)
    assert sum(c["genuine_counts"]) == 500 and sum(c["impostor_counts"]) == 5000
    k = c["thresholds"].index(0.4)
    assert abs(c["far"][k] - np.mean(i <= 0.4)) < 1e-6
    assert abs(c["frr"][k] - np.mean(g > 0.4)) < 1e-6


def test_demo_source_plays_a_photo(tmp_path):
    path = tmp_path / "face.png"
    write_image(path, np.full((40, 60, 3), 90, np.uint8))
    src = cam.DemoSource(path, fps=1000).start()
    frame, n = src.latest()
    assert frame.shape == (40, 60, 3)
    t = __import__("time")
    t.sleep(0.005)
    assert src.latest()[1] > n
    src.stop()


def test_demo_source_loops_a_video(tmp_path):
    path = tmp_path / "clip.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    for v in (0, 120, 240):
        out.write(np.full((24, 32, 3), v, np.uint8))
    out.release()
    src = cam.DemoSource(path, fps=1e6)
    seen = []
    for _ in range(7):
        frame, _ = src.latest()
        seen.append(int(frame.mean()))
    src.stop()
    assert len(seen) == 7 and seen[3] == seen[0]   # the fourth frame is the first again
