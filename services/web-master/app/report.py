import html


def _row(label, v, groups=None):
    return {"label": label, "status": v.get("status", "done"), "groups": groups or v.get("groups") or [],
            "in_channels": v.get("in_channels"), "val": v.get("val"), "test": v.get("test"), "error": v.get("error")}


def summarize(exp):
    res, scenario = exp["result"], exp["scenario"]

    if scenario == "ablation":
        rows = [_row(v["label"], v) for v in res.get("variants", [])]
        progress = {"finished": res.get("finished", 0), "total": res.get("total", len(rows))}
    else:
        m = res.get("metrics") or {}
        rows = [_row(exp["params"].get("name", "model"), {"val": m.get("val"), "test": m.get("test"),
                                                           "groups": exp["params"].get("groups"),
                                                           "status": "done" if exp["status"] == "done" else exp["status"],
                                                           "error": res.get("error")})]
        progress = {"finished": int(exp["status"] in ("done", "failed")), "total": 1}

    for r in rows:
        r["psnr"] = ((r["test"] or r["val"] or {}).get("psnr"))
        r["metric_split"] = "test" if r["test"] else ("val" if r["val"] else None)

    base = next((r["psnr"] for r in rows if r["label"] == "full" and r["psnr"] is not None), None)

    for r in rows:
        r["delta_psnr"] = None if base is None or r["psnr"] is None or r["label"] == "full" else r["psnr"] - base

    return {"experiment_id": exp["id"], "scenario": scenario, "status": exp["status"], "params": exp["params"],
            "created_at": exp.get("created_at"), "progress": progress, "rows": rows, "error": res.get("error")}


def _num(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _bars(rows):
    scored = [r for r in rows if r["psnr"] is not None]

    if not scored:
        return ""

    top, w, h, pad = max(r["psnr"] for r in scored) or 1.0, 460, 26, 150
    out = [f'<svg viewBox="0 0 {pad + w + 70} {h * len(scored) + 8}" width="100%" role="img" aria-label="PSNR by variant">']

    for i, r in enumerate(scored):
        y, bw = 4 + i * h, max(1.0, w * r["psnr"] / top)
        out.append(f'<text x="{pad - 8}" y="{y + 16}" text-anchor="end" font-size="13">{html.escape(r["label"])}</text>')
        out.append(f'<rect x="{pad}" y="{y + 3}" width="{bw:.1f}" height="{h - 8}" fill="#3b6fb6" rx="2"/>')
        out.append(f'<text x="{pad + bw + 6:.1f}" y="{y + 16}" font-size="12">{r["psnr"]:.2f}</text>')

    out.append("</svg>")

    return "".join(out)


def render_html(data):
    e = html.escape
    rows = data["rows"]
    body = []

    for r in rows:
        v, t = r["val"] or {}, r["test"] or {}
        delta = "-" if r["delta_psnr"] is None else f"{r['delta_psnr']:+.2f}"
        status = e(r["status"]) + (f" ({e(str(r['error']))})" if r["error"] else "")
        body.append(
            f"<tr><td>{e(r['label'])}</td><td>{status}</td><td>{e(', '.join(r['groups']))}</td>"
            f"<td>{r['in_channels'] if r['in_channels'] is not None else '-'}</td>"
            f"<td>{_num(v.get('psnr'), 2)}</td><td>{_num(v.get('ssim'))}</td>"
            f"<td>{_num(t.get('psnr'), 2)}</td><td>{_num(t.get('ssim'))}</td><td>{_num(t.get('mse'), 4)}</td>"
            f"<td>{delta}</td></tr>")

    p = data["progress"]
    split = next((r["metric_split"] for r in rows if r["metric_split"]), None)
    note = f"Chart: PSNR on the {e(split)} split." if split else "No quality metrics yet."
    err = f'<p class="err">Error: {e(str(data["error"]))}</p>' if data["error"] else ""
    params = ", ".join(f"{e(str(k))}={e(str(v))}" for k, v in data["params"].items())

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Experiment {data['experiment_id']} report</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;color:#222}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{border:1px solid #ccc;padding:5px 8px;text-align:right}} th{{background:#f2f4f7}}
td:nth-child(1),td:nth-child(2),td:nth-child(3),th:nth-child(1),th:nth-child(2),th:nth-child(3){{text-align:left}}
.err{{color:#b00020}} .muted{{color:#666;font-size:13px}}
</style></head><body>
<h1>{e(data['scenario']).capitalize()} report, experiment {data['experiment_id']}</h1>
<p>Status: <b>{e(data['status'])}</b> &middot; variants finished: {p['finished']}/{p['total']}</p>
<p class="muted">Parameters: {params or '-'}</p>{err}
<table><thead><tr><th>Variant</th><th>Status</th><th>Feature groups</th><th>Channels</th>
<th>Val PSNR</th><th>Val SSIM</th><th>Test PSNR</th><th>Test SSIM</th><th>Test MSE</th><th>&Delta; PSNR vs full</th></tr></thead>
<tbody>{''.join(body)}</tbody></table>
<h2>Quality by variant</h2>{_bars(rows)}
<p class="muted">{note} A negative &Delta; means the removed feature group was useful.
PSNR and SSIM are computed over geometry pixels only.</p>
</body></html>"""
