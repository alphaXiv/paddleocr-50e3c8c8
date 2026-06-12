#!/usr/bin/env python3
"""Minimal proof-of-concept for PaddleOCR-VL-1.6 (arXiv 2606.03264).

Runs the full released v1.6 pipeline (PP-DocLayoutV3 layout analysis + the
compact 0.9B VLM recognizer) on a document image and writes the structured
Markdown/JSON parse to .openresearch/artifacts/. Illustrates the paper's core
claim: a 0.9B document VLM produces high-fidelity structured parses of text,
tables and formulas.

Hardened vs the first attempt: explicit GPU device, startup device
diagnostics, and a hard per-image wall-clock guard so the run can never hang
silently.
"""
import os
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
        urllib.request.urlretrieve(url, path)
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
    # Force default device to GPU and time a matmul to prove it runs on GPU.
    try:
        paddle.set_device("gpu:0")
        a = paddle.randn([2048, 2048])
        b = paddle.randn([2048, 2048])
        paddle.device.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            c = paddle.matmul(a, b)
        paddle.device.cuda.synchronize()
        dt = time.time() - t0
        print(f"GPU matmul 20x2048^3: {dt:.3f}s "
              f"({20*2*2048**3/dt/1e12:.1f} TFLOP/s) -> GPU OK", flush=True)
    except Exception as e:
        print("GPU matmul failed:", e, flush=True)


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
        print(f"\n=== Predicting on {name} ({img}) ===", flush=True)
        # Trial 0 is a warmup that absorbs Paddle JIT/kernel compilation;
        # trials 1 and 2 are steady-state and we report their median.
        trial_seconds = []
        outputs = None
        timed_out = False
        for trial in range(3):
            label = "warmup" if trial == 0 else f"steady{trial}"
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(PER_IMAGE_TIMEOUT)
            t0 = time.time()
            try:
                outputs = list(pipeline.predict(img))
            except Timeout:
                print(f"!! TIMEOUT after {PER_IMAGE_TIMEOUT}s on {name} "
                      f"trial {trial} ({label})", flush=True)
                trial_seconds.append(float(PER_IMAGE_TIMEOUT))
                timed_out = True
                break
            finally:
                signal.alarm(0)
            dt = time.time() - t0
            trial_seconds.append(dt)
            print(f"  trial {trial} ({label}) on {name}: {dt:.2f}s, "
                  f"{len(outputs)} result block(s)", flush=True)

        if timed_out:
            summary.append({"image": name,
                            "trials": [round(t, 2) for t in trial_seconds],
                            "median_steady_seconds": PER_IMAGE_TIMEOUT,
                            "blocks": -1, "markdown_chars": 0})
            continue

        steady = trial_seconds[1:]
        # Median of trials 1 and 2 (mean of two values is the median).
        median_steady = sum(steady) / len(steady)
        print(f"Inference on {name}: warmup={trial_seconds[0]:.2f}s, "
              f"steady trials={[round(t,2) for t in steady]}, "
              f"median steady={median_steady:.2f}s, "
              f"{len(outputs)} result block(s)", flush=True)

        md_chars = 0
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
                md_chars += len(str(md))
                print(f"\n----- {stem} parsed markdown (first 2000 chars) -----",
                      flush=True)
                print(str(md)[:2000], flush=True)
        summary.append({"image": name,
                        "trials": [round(t, 2) for t in trial_seconds],
                        "median_steady_seconds": round(median_steady, 2),
                        "blocks": len(outputs), "markdown_chars": md_chars})

    files = sorted(os.listdir(ART))
    print("\n=== Artifacts produced ===", flush=True)
    for f in files:
        p = os.path.join(ART, f)
        print(f"  {f}  ({os.path.getsize(p)} bytes)", flush=True)

    eval_path = os.path.join(ART, "EVAL.md")
    with open(eval_path, "w") as f:
        f.write("# PaddleOCR-VL-1.6 minimal repro — EVAL\n\n")
        f.write("Full v1.6 pipeline (PP-DocLayoutV3 + 0.9B VLM) on document "
                "images.\n\n")
        f.write("Each image is run for 3 trials. Trial 0 is treated as a "
                "warmup that absorbs one-time Paddle JIT/kernel "
                "compilation; the headline `median steady (s)` is the "
                "median of trials 1 and 2.\n\n")
        f.write("| image | trial 0 warmup (s) | trial 1 (s) | trial 2 (s) | "
                "median steady (s) | blocks | markdown chars |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for s in summary:
            trials = list(s["trials"]) + [None, None, None]
            t0v, t1v, t2v = trials[0], trials[1], trials[2]
            def _fmt(v):
                return "-" if v is None else f"{v}"
            f.write(f"| {s['image']} | {_fmt(t0v)} | {_fmt(t1v)} | "
                    f"{_fmt(t2v)} | {s['median_steady_seconds']} | "
                    f"{s['blocks']} | {s['markdown_chars']} |\n")
        f.write("\nArtifacts: " + ", ".join(files) + "\n")
    print(f"\nWrote {eval_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
