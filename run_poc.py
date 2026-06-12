#!/usr/bin/env python3
"""Minimal proof-of-concept for PaddleOCR-VL-1.6 (arXiv 2606.03264).

Runs the full released v1.6 pipeline (PP-DocLayoutV3 layout analysis + the
compact 0.9B VLM recognizer) on several document images and writes the
structured Markdown/JSON parse to .openresearch/artifacts/. Illustrates the
paper's core claim: a 0.9B document VLM produces high-fidelity structured
parses of text, tables and formulas.

Images:
  - demo_page : multilingual (Chinese) newspaper page (text + figure + reading order)
  - demo_paper: research-paper page (English text + formulas + table)
  - table     : an explicit table image (table structure -> HTML/Markdown)

Hardened: explicit GPU device, startup device diagnostics, non-fatal image
fetch, and a hard per-image wall-clock guard so the run can never hang silently.
"""
import os
import re
import sys
import time
import signal
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(ROOT, ".openresearch", "artifacts")
IMG_DIR = os.path.join(ROOT, "demo_images")
os.makedirs(ART, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

IMAGES = {
    "demo_page": "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/paddleocr_vl_demo.png",
    "demo_paper": "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/demo_paper.png",
    "table": "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/table_recognition.jpg",
}

PER_IMAGE_TIMEOUT = 900  # seconds; guard against a silent hang


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def fetch(name, url):
    path = os.path.join(IMG_DIR, name + os.path.splitext(url)[1])
    if not os.path.exists(path):
        print(f"Downloading {name} <- {url}", flush=True)
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            print(f"  fetch failed for {name}: {e}", flush=True)
            return None
    return path


def device_diagnostics():
    import paddle
    print("=== Paddle device diagnostics ===", flush=True)
    print("paddle.__version__:", paddle.__version__, flush=True)
    print("is_compiled_with_cuda:", paddle.is_compiled_with_cuda(), flush=True)
    try:
        print("device_count:", paddle.device.cuda.device_count(), flush=True)
    except Exception as e:
        print("device_count error:", e, flush=True)
    print("get_device:", paddle.device.get_device(), flush=True)
    try:
        paddle.set_device("gpu:0")
        a = paddle.randn([2048, 2048])
        b = paddle.randn([2048, 2048])
        paddle.device.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            paddle.matmul(a, b)
        paddle.device.cuda.synchronize()
        dt = time.time() - t0
        print(f"GPU matmul 20x2048^3 in {dt:.3f}s -> GPU OK", flush=True)
    except Exception as e:
        print("GPU matmul failed:", e, flush=True)


def content_flags(md):
    """Detect table / formula / heading markers in parsed markdown."""
    has_table = bool(re.search(r"<table|</td>|\|\s*-{2,}\s*\|", md)) or md.count("|") > 8
    has_formula = bool(re.search(r"\$\$|\\frac|\\sum|\\int|\\begin\{|\\alpha|\\theta|\$.+\$", md))
    has_heading = bool(re.search(r"^#{1,6}\s", md, re.M))
    return has_table, has_formula, has_heading


def main():
    device_diagnostics()

    from paddleocr import PaddleOCRVL

    summary = []
    for version in ["v1.5", "v1.6"]:
        print(f"\nConstructing PaddleOCR-VL {version} pipeline on gpu...",
              flush=True)
        t0 = time.time()
        pipeline = PaddleOCRVL(pipeline_version=version, device="gpu:0")
        print(f"Pipeline {version} ready in {time.time()-t0:.1f}s", flush=True)

        ver_art = os.path.join(ART, version)
        os.makedirs(ver_art, exist_ok=True)

        for name, url in IMAGES.items():
            img = fetch(name, url)
            if img is None:
                continue
            print(f"\n=== [{version}] Predicting on {name} ({img}) ===",
                  flush=True)
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(PER_IMAGE_TIMEOUT)
            t0 = time.time()
            try:
                outputs = list(pipeline.predict(img))
            except Timeout:
                print(f"!! TIMEOUT after {PER_IMAGE_TIMEOUT}s on "
                      f"{name} ({version})", flush=True)
                summary.append({"image": name, "version": version,
                                "seconds": PER_IMAGE_TIMEOUT, "blocks": -1,
                                "chars": 0, "table": False, "formula": False,
                                "heading": False})
                continue
            finally:
                signal.alarm(0)
            dt = time.time() - t0
            print(f"Inference [{version}] on {name}: {dt:.1f}s, "
                  f"{len(outputs)} result block(s)", flush=True)

            md_all = ""
            for i, res in enumerate(outputs):
                stem = f"{name}_{i}"
                try:
                    res.save_to_markdown(save_path=ver_art)
                except Exception as e:
                    print(f"  save_to_markdown failed: {e}", flush=True)
                try:
                    res.save_to_json(save_path=ver_art)
                except Exception as e:
                    print(f"  save_to_json failed: {e}", flush=True)
                md = getattr(res, "markdown", None)
                if isinstance(md, dict):
                    md = md.get("markdown_texts") or md.get("text") or str(md)
                if md:
                    md_all += str(md)
                    print(f"\n----- [{version}] {stem} parsed markdown "
                          f"(first 1800 chars) -----", flush=True)
                    print(str(md)[:1800], flush=True)
            has_t, has_f, has_h = content_flags(md_all)
            print(f"\n[{version}][{name}] content flags: table={has_t} "
                  f"formula={has_f} heading={has_h}", flush=True)
            summary.append({"image": name, "version": version,
                            "seconds": round(dt, 1), "blocks": len(outputs),
                            "chars": len(md_all), "table": has_t,
                            "formula": has_f, "heading": has_h})

        # release pipeline before constructing next version
        del pipeline
        try:
            import paddle
            paddle.device.cuda.empty_cache()
        except Exception:
            pass

    files = []
    print("\n=== Artifacts produced ===", flush=True)
    for root, _, fnames in os.walk(ART):
        for fn in sorted(fnames):
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, ART)
            files.append(rel)
            print(f"  {rel}  ({os.path.getsize(p)} bytes)", flush=True)

    # Group summary by image so v1.5 and v1.6 rows sit side-by-side per doc.
    by_image = {}
    for s in summary:
        by_image.setdefault(s["image"], {})[s["version"]] = s

    eval_path = os.path.join(ART, "EVAL.md")
    with open(eval_path, "w") as f:
        f.write("# PaddleOCR-VL v1.5 vs v1.6 head-to-head — EVAL\n\n")
        f.write("Full PaddleOCR-VL pipeline (PP-DocLayoutV3 + VLM recognizer) "
                "run twice on the same document images on a single A40 GPU, "
                "once with `pipeline_version='v1.5'` and once with "
                "`pipeline_version='v1.6'`. This directly probes the paper's "
                "central claim that the v1.6 compact 0.9B VLM improves on v1.5 "
                "on the same documents.\n\n")
        f.write("| image | version | seconds | blocks | md chars | table | "
                "formula | heading |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for name in IMAGES.keys():
            for version in ["v1.5", "v1.6"]:
                s = by_image.get(name, {}).get(version)
                if s is None:
                    continue
                f.write(f"| {s['image']} | {s['version']} | {s['seconds']} | "
                        f"{s['blocks']} | {s['chars']} | {s['table']} | "
                        f"{s['formula']} | {s['heading']} |\n")
        f.write("\nArtifacts: " + ", ".join(files) + "\n")
    print(f"\nWrote {eval_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
