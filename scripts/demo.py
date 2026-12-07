#!/usr/bin/env python3
import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://localhost:8080"


def call(method, path, body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"content-type": "application/json"} if data else {})

    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw, ctype = r.status, r.read(), r.headers.get("content-type", "")
    except urllib.error.HTTPError as e:
        status, raw, ctype = e.code, e.read(), e.headers.get("content-type", "")
    except urllib.error.URLError as e:
        sys.exit(f"cannot reach {BASE}: {e.reason}. Is the stack running? (docker compose up -d --build)")

    text = raw.decode("utf-8", "replace")

    return status, (json.loads(text) if "json" in ctype else text)


def step(title):
    print(f"\n=== {title}")


def detail(payload):
    return payload.get("detail", payload) if isinstance(payload, dict) else payload


def wait_for_system(timeout):
    step("0. System status")
    end = time.time() + timeout

    while True:
        status, services = call("GET", "/status", timeout=10) if _alive() else (0, {})

        if status == 200 and all(v == "ok" for v in services.values()):
            break

        if time.time() > end:
            sys.exit(f"system is not ready: {services}")

        time.sleep(3)

    for name, state in services.items():
        print(f"  {name:14s} {state}")


def _alive():
    try:
        urllib.request.urlopen(BASE + "/health", timeout=3).read()

        return True
    except (urllib.error.URLError, OSError):
        return False


def load_data(args):
    step("1. Scenario load_data: Collector -> Web Master -> Storage")
    status, ds = call("GET", "/dataset")
    total = ds["collector"]["total"]
    print(f"  Collector holds {total} frames; Storage holds {ds['stored_frames']['total']}")
    cursor, loaded, failed, first = 0, 0, 0, True

    while cursor < total:
        status, rep = call("POST", f"/scenarios/load_data?size=64&reset={'true' if first else 'false'}")
        first = False

        if status not in (200, 207):
            sys.exit(f"load_data failed: HTTP {status}: {detail(rep)}")

        cursor, loaded, failed = rep["collector"]["cursor"], loaded + rep["loaded"], failed + len(rep["failed"])
        print(f"  batch: loaded {rep['loaded']} (created {rep['created']}, updated {rep['updated']}), "
              f"failed {len(rep['failed'])}; cursor {cursor}/{total}")

    _, ds = call("GET", "/dataset")
    s = ds["stored_frames"]
    print(f"  Storage now holds {s['total']} frames: train={s['train']} val={s['val']} test={s['test']}")

    if failed:
        print(f"  WARNING: {failed} frames failed to load, see GET /experiments?scenario=load_data")


def ensure_dataset():
    _, ds = call("GET", "/dataset")
    s = ds["stored_frames"]

    if not (s["train"] and s["test"]):
        sys.exit(f"Storage has no train/test frames ({s}); run without --skip-load first")


def train(args):
    step("2. Scenario train (ML): train the shading network")
    status, r = call("POST", "/scenarios/train", {"name": args.name, "epochs": args.epochs})

    if status != 202:
        sys.exit(f"train rejected: HTTP {status}: {detail(r)}")

    exp_id, started = r["experiment_id"], time.time()
    print(f"  experiment {exp_id}, ML job {r['job_id']}")
    shown, bad = 0, 0

    while True:
        status, s = call("GET", f"/scenarios/train/{exp_id}?wait_sec=10")

        if status != 200:
            bad += 1

            if bad > 3:
                sys.exit(f"cannot read training state: HTTP {status}: {detail(s)}")

            time.sleep(2)
            continue

        bad = 0

        job = s.get("job")

        if job and job["epoch"] != shown:
            shown = job["epoch"]
            last = job["last"] or {}
            print(f"  epoch {job['epoch']}/{job['epochs']}: train_loss={last.get('train_loss', float('nan')):.5f} "
                  f"val_psnr={last.get('val_psnr', float('nan')):.2f} dB")

        if s["status"] == "done":
            break

        if s["status"] == "failed":
            sys.exit(f"training failed: {s['result'].get('error')}")

        if time.time() - started > args.timeout:
            sys.exit("training timeout")

    res = s["result"]
    m = res["metrics"]
    print(f"  model '{res['name']}' v{res['version']} registered (id {res['model_id']}) in {time.time() - started:.0f} s")
    print(f"  validation: PSNR {m['val']['psnr']:.2f} dB, SSIM {m['val']['ssim']:.3f}")

    if "test" in m:
        print(f"  test:       PSNR {m['test']['psnr']:.2f} dB, SSIM {m['test']['ssim']:.3f}")


def render(args, out):
    step("3. Scenario render: network output vs ground truth")
    _, frames = call("GET", "/frames?split=test&limit=1")

    if not frames["items"]:
        sys.exit("no test frames in Storage")

    frame = frames["items"][0]
    status, r = call("POST", "/scenarios/render", {"name": args.name, "frame_id": frame["id"]})

    if status != 200:
        sys.exit(f"render failed: HTTP {status}: {detail(r)}")

    m = r["metrics"]
    print(f"  frame #{frame['id']} ({frame['scene']}), model {r['model']['name']} v{r['model']['version']}: "
          f"PSNR {m['psnr']:.2f} dB, SSIM {m['ssim']:.3f}, MSE {m['mse']:.4f}")
    out.mkdir(parents=True, exist_ok=True)

    for key, fname in (("target_png", "reference.png"), ("prediction_png", "prediction.png")):
        (out / fname).write_bytes(base64.b64decode(r["images"][key]))

    print(f"  images saved: {out / 'reference.png'}, {out / 'prediction.png'}")


def ablation(args, out):
    step("4. Scenario ablation (ML): importance of feature groups")
    body = {"epochs": args.ablation_epochs, "name_prefix": "demo-abl"}

    if args.ablation_groups:
        body["groups"] = args.ablation_groups.split(",")

    status, r = call("POST", "/scenarios/ablation", body)

    if status == 409:
        sys.exit(f"another ablation is running: {detail(r)}")

    if status != 202:
        sys.exit(f"ablation rejected: HTTP {status}: {detail(r)}")

    exp_id, started, shown, bad = r["experiment_id"], time.time(), -1, 0
    print(f"  experiment {exp_id}, variants: {', '.join(r['variants'])}")

    while True:
        status, st = call("GET", f"/scenarios/ablation/{exp_id}")

        if status != 200:
            bad += 1

            if bad > 3:
                sys.exit(f"cannot read ablation state: HTTP {status}: {detail(st)}")

            time.sleep(2)
            continue

        bad = 0

        if st["finished"] != shown:
            shown = st["finished"]
            print(f"  finished {shown}/{st['total']} variants")

        if st["status"] != "running":
            break

        if time.time() - started > args.timeout:
            sys.exit("ablation timeout")

        time.sleep(3)

    step("5. Scenario report")
    _, rep = call("GET", f"/scenarios/report/{exp_id}?format=json")
    print(f"  {'variant':14s} {'status':8s} {'test PSNR':>10s} {'delta vs full':>14s}")

    for row in rep["rows"]:
        psnr = "-" if row["psnr"] is None else f"{row['psnr']:.2f}"
        delta = "-" if row["delta_psnr"] is None else f"{row['delta_psnr']:+.2f}"
        print(f"  {row['label']:14s} {row['status']:8s} {psnr:>10s} {delta:>14s}")

    _, html = call("GET", f"/scenarios/report/{exp_id}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation_report.html").write_text(html, encoding="utf-8")
    print(f"  HTML report saved: {out / 'ablation_report.html'}")


def errors():
    step("6. Error handling (each request below is expected to fail)")
    checks = [
        ("render with an unknown model", "POST", "/scenarios/render", {"name": "no-such-model", "frame_id": 1}, 404),
        ("render without a model reference", "POST", "/scenarios/render", {"frame_id": 1}, 422),
        ("train with an unknown architecture", "POST", "/scenarios/train", {"name": "bad", "arch": "nope"}, 422),
        ("load_data with an invalid batch size", "POST", "/scenarios/load_data?size=0", None, 422),
        ("read a missing model", "GET", "/models/999999", None, 404),
        ("read a missing experiment", "GET", "/experiments/999999", None, 404),
    ]
    bad = 0

    for title, method, path, body, expected in checks:
        status, r = call(method, path, body)
        ok = status == expected
        bad += not ok
        print(f"  [{'ok' if ok else 'FAIL'}] {title}: HTTP {status} {str(detail(r))[:70]}")

    if bad:
        sys.exit(f"{bad} error-handling checks did not behave as expected")


def history():
    step("7. History kept in Storage")
    _, exps = call("GET", "/experiments?limit=1")
    print(f"  experiments recorded: {exps['total']}")

    for scenario in ("load_data", "train", "render", "ablation"):
        _, e = call("GET", f"/experiments?scenario={scenario}&limit=1")
        print(f"    {scenario:10s} {e['total']}")

    _, models = call("GET", "/models")
    print(f"  registered models: {len(models['items'])}")


def main():
    global BASE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=BASE, help="Web Master address (default: %(default)s)")
    p.add_argument("--name", default="demo", help="name of the model to train (default: %(default)s)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--skip-load", action="store_true", help="do not load data (it is already in Storage)")
    p.add_argument("--ablation", action="store_true", help="also run the ablation scenario and build the report")
    p.add_argument("--ablation-epochs", type=int, default=3)
    p.add_argument("--ablation-groups", default="", help="comma-separated feature groups (default: all)")
    p.add_argument("--out", default="docs/demo_output", help="directory for pictures and the report")
    p.add_argument("--timeout", type=int, default=3600, help="limit for each long step, seconds")
    args = p.parse_args()
    BASE = args.url.rstrip("/")
    out = Path(args.out)

    wait_for_system(120)

    if args.skip_load:
        ensure_dataset()
    else:
        load_data(args)

    train(args)
    render(args, out)

    if args.ablation:
        ablation(args, out)

    errors()
    history()
    print("\nDemo finished. Open http://localhost:8050 for the GUI.")


if __name__ == "__main__":
    main()
