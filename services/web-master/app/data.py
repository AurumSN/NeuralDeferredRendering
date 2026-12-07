from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .clients import detail, request

router = APIRouter(tags=["data"])


def _forward(path, params=None):
    r = request("storage", "GET", path, params=params)

    return JSONResponse(r.json(), status_code=r.status_code)


@router.get("/experiments", summary="История выполнения сценариев (фильтры: scenario, status; limit, offset)")
def list_experiments(req: Request):
    return _forward("/experiments", dict(req.query_params))


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: int):
    return _forward(f"/experiments/{experiment_id}")


@router.get("/frames", summary="Загруженные кадры (фильтры: scene, split, gbuffer_path; limit, offset)")
def list_frames(req: Request):
    return _forward("/frames", dict(req.query_params))


@router.get("/frames/{frame_id}")
def get_frame(frame_id: int):
    return _forward(f"/frames/{frame_id}")


@router.get("/dataset", summary="Состояние источника данных и число загруженных кадров по split")
def dataset():
    info = request("collector", "GET", "/info")
    stored = {}

    for split in ("train", "val", "test"):
        r = request("storage", "GET", "/frames", params={"split": split, "limit": 1})
        stored[split] = r.json()["total"] if r.status_code == 200 else None

    stored["total"] = sum(v or 0 for v in stored.values())

    return {
        "collector": info.json() if info.status_code == 200 else {"error": detail(info)},
        "stored_frames": stored,
    }
