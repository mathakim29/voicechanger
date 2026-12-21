import atexit
import gc
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import tempfile
import numpy as np
import torch
import soundfile as sf
from inferrvc import RVC
from inferrvc.configs.config import Config

_orig_torch_load = torch.load
torch.load = lambda *args, **kwargs: _orig_torch_load(*args, **{**kwargs, "weights_only": kwargs.get("weights_only", False)})

CHUNK_SECONDS = 10


def _clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_clear_cuda()
atexit.register(_clear_cuda)


def convert(audio_path: str, model_path: str, index_path: str, out_path: str, pitch: int = 0):
    _clear_cuda()
    try:
        data, sr = sf.read(audio_path)
        if data.ndim > 1:
            data = data.mean(axis=1)

        cfg = Config()
        cfg.is_half = False
        rvc = RVC(model=model_path, index=index_path, config=cfg)

        chunk_size = sr * CHUNK_SECONDS
        if len(data) <= chunk_size:
            if data.ndim > 1 or os.path.exists(audio_path):
                sf.write(audio_path, data, sr)
            with torch.inference_mode():
                audio = rvc(audio_path, f0_up_key=pitch, f0_method="rmvpe")
            sf.write(out_path, audio.detach().cpu().numpy().squeeze(), rvc.tgt_sr)
            return

        outputs = []
        with tempfile.TemporaryDirectory() as chunk_dir:
            for i in range(0, len(data), chunk_size):
                chunk = data[i : i + chunk_size]
                chunk_path = os.path.join(chunk_dir, f"chunk_{i}.wav")
                sf.write(chunk_path, chunk, sr)
                with torch.inference_mode():
                    audio = rvc(chunk_path, f0_up_key=pitch, f0_method="rmvpe")
                outputs.append(audio.detach().cpu().numpy().squeeze())
                del audio
                _clear_cuda()

        sf.write(out_path, np.concatenate(outputs), rvc.tgt_sr)
    finally:
        rvc = None
        _clear_cuda()
