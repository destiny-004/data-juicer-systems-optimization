"""Load and dispatch the bounded 2× YUV420p area/letterbox fast path."""

import ctypes
import subprocess
from pathlib import Path

import av


def build_kernel(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("box2.c")
    command = ["gcc", "-O3", "-fPIC", "-shared", "-std=c11", "-Wall", "-Wextra",
               "-fno-tree-vectorize", str(source), "-o", str(path)]
    subprocess.run(command, check=True)
    return command


def load_kernel(path, force_scalar=False):
    binding = ctypes.CDLL(str(path))
    binding.has_avx2.argtypes = []
    binding.has_avx2.restype = ctypes.c_int
    box = binding.box2_letterbox
    box.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_ssize_t,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint8, ctypes.c_int]
    box.restype = None
    avx = bool(binding.has_avx2()) and not force_scalar

    def convert(frame):
        if (frame.width, frame.height, frame.format.name) != (1280, 720, "yuv420p"):
            raise ValueError("The box kernel requires 1280×720 YUV420p input")
        if frame.color_range not in (0, 1):
            raise ValueError("The box kernel expects video-range YUV")
        output = av.VideoFrame(640, 384, "yuv420p")
        output.pts, output.time_base = frame.pts, frame.time_base
        output.color_range, output.colorspace = frame.color_range, frame.colorspace
        for i, (source, destination) in enumerate(zip(frame.planes, output.planes)):
            box(source.buffer_ptr, source.line_size, destination.buffer_ptr, destination.line_size,
                destination.width, source.height // 2, destination.height, 16 if i == 0 else 128, avx)
        return output

    return convert, "avx2" if avx else "scalar fallback"
