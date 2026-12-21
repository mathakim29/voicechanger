# /// script
# requires-python = "==3.10.*"
# dependencies = [
#   "setuptools<81",
#   "fastapi",
#   "uvicorn",
#   "python-multipart",
#   "inferrvc",
#   "soundfile",
# ]
# ///

import sys
sys.dont_write_bytecode = True

import os
import shutil
import tempfile
import zipfile
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from .worker import convert

app = FastAPI()


@app.post("/convert")
def convert_audio(
    audio: UploadFile = File(...),
    model_zip: UploadFile = File(...),
    pitch: int = Form(0),
):
    tmp = tempfile.mkdtemp()
    audio_path = os.path.join(tmp, audio.filename or "input.wav")
    zip_path = os.path.join(tmp, "model.zip")
    extract_dir = os.path.join(tmp, "extracted")
    out_path = os.path.join(tmp, "output.wav")

    with open(audio_path, "wb") as f:
        shutil.copyfileobj(audio.file, f)
    with open(zip_path, "wb") as f:
        shutil.copyfileobj(model_zip.file, f)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    except zipfile.BadZipFile:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Invalid zip file")

    model_path = None
    index_path = None
    for root, _, files in os.walk(extract_dir):
        for name in files:
            if name.endswith(".pth") and not model_path:
                model_path = os.path.join(root, name)
            elif name.endswith(".index") and not index_path:
                index_path = os.path.join(root, name)

    if not model_path or not index_path:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(
            status_code=400,
            detail="Zip must contain both a .pth and a .index file",
        )

    convert(audio_path, model_path, index_path, out_path, pitch=pitch)

    return FileResponse(
        out_path,
        media_type="audio/wav",
        filename="output.wav",
        background=BackgroundTask(shutil.rmtree, tmp, ignore_errors=True),
    )


app.mount(
    "/",
    StaticFiles(directory=os.path.join(os.path.dirname(__file__), "public"), html=True),
    name="public",
)


def main():
    uvicorn.run(app, host="0.0.0.0", port=9403)


if __name__ == "__main__":
    main()