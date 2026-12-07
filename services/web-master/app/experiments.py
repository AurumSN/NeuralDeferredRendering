import logging

from fastapi import HTTPException

from .clients import detail, request

log = logging.getLogger("web-master")


def create(scenario, params, status="running"):
    r = request("storage", "POST", "/experiments", json={"scenario": scenario, "params": params, "status": status})

    if r.status_code != 201:
        raise HTTPException(502, f"storage: cannot create experiment: {r.status_code}: {detail(r)}")

    return r.json()["id"]


def update(exp_id, status, result):
    try:
        r = request("storage", "PATCH", f"/experiments/{exp_id}", json={"status": status, "result": result})
        ok = r.status_code == 200
    except HTTPException:
        ok = False

    if not ok:
        log.error("cannot update experiment %s", exp_id)

    return ok


def get(exp_id, scenarios=None):
    r = request("storage", "GET", f"/experiments/{exp_id}")

    if r.status_code == 404:
        raise HTTPException(404, f"experiment {exp_id} not found")

    if r.status_code != 200:
        raise HTTPException(502, f"storage: GET /experiments/{exp_id} -> {r.status_code}: {detail(r)}")

    exp = r.json()

    if scenarios and exp["scenario"] not in scenarios:
        raise HTTPException(404, f"experiment {exp_id} is a {exp['scenario']!r} run, expected {' or '.join(scenarios)}")

    return exp
