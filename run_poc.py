#!/usr/bin/env python3
"""Minimal proof-of-concept for PaddleOCR-VL-1.6 (arXiv 2606.03264).

Runs the full released v1.6 pipeline (PP-DocLayoutV3 layout analysis + the
compact 0.9B VLM recognizer) on several document images and writes the
structured Markdown/JSON parse to .openresearch/artifacts/. Illustrates the
paper's core claim: a 0.9B document VLM produces high-fidelity structured
parses of text, tables and formulas.

For contrast, also runs the legacy non-VLM `PPStructureV3` document pipeline
on the same images and appends baseline (seconds/chars/table/formula)
columns to the EVAL.md table.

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
    print("\nConstructing PaddleOCR-VL v1.6 pipeline on gpu...", flush=True)
    t0 = time.time()
    pipeline = PaddleOCRVL(pipeline_version="v1.6", device="gpu:0")
    print(f"Pipeline ready in {time.time()-t0:.1f}s", flush=True)

    summary = []
    for name, url in IMAGES.items():
        img = fetch(name, url)
        if img is None:
            continue
        print(f"\n=== Predicting on {name} ({img}) ===", flush=True)
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(PER_IMAGE_TIMEOUT)
        t0 = time.time()
        try:
            outputs = list(pipeline.predict(img))
        except Timeout:
            print(f"!! TIMEOUT after {PER_IMAGE_TIMEOUT}s on {name}", flush=True)
            summary.append({"image": name, "seconds": PER_IMAGE_TIMEOUT,
                            "blocks": -1, "chars": 0, "table": False,
                            "formula": False, "heading": False})
            continue
        finally:
            signal.alarm(0)
        dt = time.time() - t0
        print(f"Inference on {name}: {dt:.1f}s, {len(outputs)} result block(s)",
              flush=True)

        md_all = ""
        for i, res in enumerate(outputs):
            stem = f"{name}_{i}"
            try:
                res.save_to_markdown(save_path=ART)
            except Exception as e:
                print(f"  save_to_markdown failed: {e}", flush=True)
            try:
                res.save_to_json(save_path=ART)
            except Exception as e:
                print(f"  save_to_json failed: {e}", flush=True)
            md = getattr(res, "markdown", None)
            if isinstance(md, dict):
                md = md.get("markdown_texts") or md.get("text") or str(md)
            if md:
                md_all += str(md)
                print(f"\n----- {stem} parsed markdown (first 1800 chars) -----",
                      flush=True)
                print(str(md)[:1800], flush=True)
        has_t, has_f, has_h = content_flags(md_all)
        print(f"\n[{name}] content flags: table={has_t} formula={has_f} "
              f"heading={has_h}", flush=True)
        summary.append({"image": name, "seconds": round(dt, 1),
                        "blocks": len(outputs), "chars": len(md_all),
                        "table": has_t, "formula": has_f, "heading": has_h})

    # --- PP-StructureV3 baseline (legacy non-VLM document pipeline) ---
    from paddleocr import PPStructureV3
    print("\nConstructing PP-StructureV3 baseline pipeline on gpu...", flush=True)
    t0 = time.time()
    baseline_pipeline = PPStructureV3(device="gpu:0")
    print(f"Baseline pipeline ready in {time.time()-t0:.1f}s", flush=True)

    baseline = {}
    for name, url in IMAGES.items():
        img = fetch(name, url)
        if img is None:
            continue
        print(f"\n=== [baseline PP-StructureV3] Predicting on {name} ({img}) ===",
              flush=True)
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(PER_IMAGE_TIMEOUT)
        t0 = time.time()
        try:
            outputs = list(baseline_pipeline.predict(img))
        except Timeout:
            print(f"!! TIMEOUT after {PER_IMAGE_TIMEOUT}s on {name} (baseline)",
                  flush=True)
            baseline[name] = {"seconds": PER_IMAGE_TIMEOUT, "chars": 0,
                              "table": False, "formula": False}
            continue
        except Exception as e:
            print(f"!! baseline predict failed on {name}: {e}", flush=True)
            baseline[name] = {"seconds": round(time.time() - t0, 1),
                              "chars": 0, "table": False, "formula": False}
            continue
        finally:
            signal.alarm(0)
        dt = time.time() - t0
        print(f"Baseline inference on {name}: {dt:.1f}s, {len(outputs)} "
              f"result block(s)", flush=True)

        md_all = ""
        for i, res in enumerate(outputs):
            stem = f"baseline_{name}_{i}"
            try:
                res.save_to_markdown(save_path=os.path.join(ART, stem))
            except Exception as e:
                print(f"  [baseline] save_to_markdown failed: {e}", flush=True)
            try:
                res.save_to_json(save_path=os.path.join(ART, stem))
            except Exception as e:
                print(f"  [baseline] save_to_json failed: {e}", flush=True)
            md = getattr(res, "markdown", None)
            if isinstance(md, dict):
                md = md.get("markdown_texts") or md.get("text") or str(md)
            if md:
                md_all += str(md)
        has_t, has_f, _ = content_flags(md_all)
        print(f"[baseline {name}] content flags: table={has_t} "
              f"formula={has_f}", flush=True)
        baseline[name] = {"seconds": round(dt, 1), "chars": len(md_all),
                          "table": has_t, "formula": has_f}

    files = sorted(os.listdir(ART))
    print("\n=== Artifacts produced ===", flush=True)
    for f in files:
        p = os.path.join(ART, f)
        if os.path.isfile(p):
            print(f"  {f}  ({os.path.getsize(p)} bytes)", flush=True)

    eval_path = os.path.join(ART, "EVAL.md")
    with open(eval_path, "w") as f:
        f.write("# PaddleOCR-VL-1.6 minimal repro — EVAL\n\n")
        f.write("Full v1.6 pipeline (PP-DocLayoutV3 + compact 0.9B VLM) on "
                "document images, run on a single A40 GPU. The trailing "
                "`base_*` columns are the legacy non-VLM `PPStructureV3` "
                "baseline run on the same images for direct contrast.\n\n")
        f.write("| image | seconds | blocks | md chars | table | formula | "
                "heading | base_seconds | base_chars | base_table | "
                "base_formula |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for s in summary:
            b = baseline.get(s["image"], {"seconds": "-", "chars": "-",
                                          "table": "-", "formula": "-"})
            f.write(f"| {s['image']} | {s['seconds']} | {s['blocks']} | "
                    f"{s['chars']} | {s['table']} | {s['formula']} | "
                    f"{s['heading']} | {b['seconds']} | {b['chars']} | "
                    f"{b['table']} | {b['formula']} |\n")
        f.write("\nArtifacts: " + ", ".join(files) + "\n")
    print(f"\nWrote {eval_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
