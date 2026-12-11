from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from models.database import get_db
from routers.auth import require_auth
from services import chunked_upload as cu
from services.path_utils import get_upload_root, to_portable_upload_path
from services.task_access import get_task_for_user

router = APIRouter(prefix="/api/files/chunked", tags=["chunked-upload"])

UPLOAD_DIR = get_upload_root()


class InitBody(BaseModel):
    task_id: str
    filename: str
    total_size: int = Field(gt=0)
    chunk_size: int = Field(gt=0)
    subdir: Optional[str] = None


def _owner(user: dict) -> str:
    return str(user.get("user_id"))


def _meta_for(upload_id: str, user: dict) -> dict:
    try:
        meta = cu.get_meta(UPLOAD_DIR, upload_id)
    except cu.UploadError as e:
        raise HTTPException(status_code=404, detail=str(e))
    if meta["owner"] != _owner(user):
        raise HTTPException(status_code=404, detail="upload session not found")
    return meta


@router.post("/init")
def init_upload(body: InitBody, current_user: dict = Depends(require_auth), db: Session = Depends(get_db)):
    get_task_for_user(db, body.task_id, current_user)
    try:
        meta = cu.init_session(UPLOAD_DIR, _owner(current_user), body.task_id, body.filename,
                               body.total_size, body.chunk_size, body.subdir or "")
    except cu.UploadError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"code": 0, "msg": "ok", "data": {"upload_id": meta["upload_id"], "total_chunks": meta["total_chunks"]}}


@router.get("/{upload_id}")
def upload_status(upload_id: str, current_user: dict = Depends(require_auth)):
    meta = _meta_for(upload_id, current_user)
    return {"code": 0, "msg": "ok", "data": {
        "received": cu.received_chunks(UPLOAD_DIR, upload_id), "total_chunks": meta["total_chunks"]}}


@router.put("/{upload_id}/chunk/{index}")
async def put_chunk(upload_id: str, index: int, request: Request, current_user: dict = Depends(require_auth)):
    _meta_for(upload_id, current_user)
    data = await request.body()
    try:
        cu.save_chunk(UPLOAD_DIR, upload_id, index, data)
    except cu.UploadError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"code": 0, "msg": "ok", "data": {"index": index}}


@router.post("/{upload_id}/complete")
def complete_upload(upload_id: str, current_user: dict = Depends(require_auth), db: Session = Depends(get_db)):
    meta = _meta_for(upload_id, current_user)
    task = get_task_for_user(db, meta["task_id"], current_user)
    task_root = (UPLOAD_DIR / meta["task_id"]).resolve()
    dest = (task_root / meta["subdir"]).resolve() if meta["subdir"] else task_root
    if not dest.is_relative_to(task_root):
        raise HTTPException(status_code=400, detail="Invalid path")
    try:
        target = cu.assemble(UPLOAD_DIR, upload_id, dest)
    except cu.UploadError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if meta["subdir"] == "images":
        task.image_dir = to_portable_upload_path(dest, UPLOAD_DIR)
        db.commit()
    elif meta["subdir"] == "incremental_images":
        task.incremental_image_dir = to_portable_upload_path(dest, UPLOAD_DIR)
        db.commit()
    return {"code": 0, "msg": "ok", "data": {"path": str(target)}}
