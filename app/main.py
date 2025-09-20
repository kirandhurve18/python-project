# app/main.py
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
import tempfile
import os
import requests

# import json
from typing import List

# import the unchanged pipeline entrypoint
from processor import process_menu_documents
from app.imagen import generate_item_images

app = FastAPI()


class FileRequest(BaseModel):
    unique_id: str
    callback_url: str
    files: List[str]  # filenames or S3 keys (you will implement S3 fetch)


def _download_files_to_local(files: List[str], download_dir: str) -> List[str]:
    """
    Minimal placeholder: if 'files' are URLs, download them into download_dir.
    If they'll be S3 keys, replace this function with S3 download (in storage_s3.py)
    """
    local_paths = []
    for f in files:
        if f.startswith("http://") or f.startswith("https://"):
            r = requests.get(f, timeout=30)
            if r.status_code != 200:
                raise Exception(f"Failed to download {f}: {r.status_code}")
            local_path = os.path.join(download_dir, os.path.basename(f))
            with open(local_path, "wb") as fh:
                fh.write(r.content)
            local_paths.append(local_path)
        else:
            # assume local file path (for quick testing)
            local_paths.append(f)
    return local_paths


def _post_callback(callback_url: str, payload: dict):
    try:
        requests.post(callback_url, json=payload, timeout=30)
    except Exception as e:
        # log and ignore (or persist for retry)
        print("Callback failed:", e)


@app.post("/process")
async def process_request(req: FileRequest, background_tasks: BackgroundTasks):
    # create temp dir to hold downloaded files
    tmpdir = tempfile.mkdtemp(prefix=f"menuproc_{req.unique_id}_")
    try:
        local_files = _download_files_to_local(req.files, tmpdir)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch files: {e}")

    # run pipeline in background so FastAPI returns quickly (or run sync if you want)
    def _worker():
        try:
            # Step 1: Parse menu → CSV
            output_csv = process_menu_documents(local_files)

            # Step 2: Load parsed items into dicts
            import pandas as pd

            df = pd.read_csv(output_csv)
            items = df.to_dict(orient="records")

            # Step 3: Generate images (reuse existing + generate new ones)
            bucket_name = os.environ.get("S3_BUCKET_NAME", "your-s3-bucket")
            items_with_images = generate_item_images(items, bucket_name=bucket_name)

            # Step 4: Build final JSON payload
            payload = {"unique_id": req.unique_id, "items": items_with_images}
            _post_callback(req.callback_url, payload)

        except Exception as exc:
            payload = {"unique_id": req.unique_id, "error": str(exc)}
            _post_callback(req.callback_url, payload)
        finally:
            # cleanup
            try:
                for p in local_files:
                    if os.path.exists(p) and p.startswith(tmpdir):
                        os.remove(p)
                os.rmdir(tmpdir)
            except Exception:
                pass

    background_tasks.add_task(_worker)
    return {"status": "accepted", "unique_id": req.unique_id}
