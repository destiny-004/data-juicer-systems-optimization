"""One-pass reference and a worker-local libav pipeline."""

import subprocess
from fractions import Fraction

import av

TARGET_WIDTH = 640
TARGET_HEIGHT = 384
FRAME_RATE = 24
TIME_BASE = Fraction(1, 12288)
SCALE = {"w": 640, "h": 360, "flags": "bicubic", "force_original_aspect_ratio": "decrease",
         "force_divisible_by": 2}
PAD = {"w": 640, "h": 384, "x": "trunc((ow-iw)/4)*2", "y": "trunc((oh-ih)/4)*2",
       "color": "black"}
ENCODER_OPTS = {"preset": "veryfast", "crf": "0"}


def options(settings):
    return ":".join(f"{key}={value}" for key, value in settings.items())


def cli_command(binary, source, target, threads, complex_graph=None):
    command = [binary, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if threads:
        command += ["-threads:v", str(threads)]
    command += ["-i", str(source)]
    if complex_graph:
        graph, mapped = complex_graph
        if threads:
            command += ["-filter_complex_threads", "1"]
        command += ["-filter_complex", graph, "-map", mapped]
    else:
        if threads:
            command += ["-filter_threads", "1"]
        command += ["-map", "0:v:0", "-vf", f"scale={options(SCALE)},pad={options(PAD)},setsar=1"]
    command += ["-an", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", ENCODER_OPTS["preset"],
                "-crf", ENCODER_OPTS["crf"], "-pix_fmt", "yuv420p", "-enc_time_base", "1:12288"]
    if threads:
        command += ["-threads:v", str(threads)]
    return [*command, str(target)]


def call_cli(command):
    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return result.stderr


def native_transcode(source, target, threads):
    """Decode, filter and encode compressed video without a subprocess or raw-frame pipe."""
    with av.open(str(source)) as inp, av.open(str(target), "w", format="mp4") as out:
        stream = inp.streams.video[0]
        if stream.average_rate != FRAME_RATE or stream.codec_context.format.name != "yuv420p":
            raise ValueError("Revision expects inputs prepared as 24 fps YUV420p video")
        stream.codec_context.thread_count = threads
        stream.codec_context.thread_type = "AUTO"
        filter_graph = av.filter.Graph()
        src = filter_graph.add_buffer(template=stream)
        scale = filter_graph.add("scale", options(SCALE) + ":threads=1")
        pad = filter_graph.add("pad", options(PAD))
        square = filter_graph.add("setsar", "1")
        sink = filter_graph.add("buffersink")
        filter_graph.link_nodes(src, scale, pad, square, sink)
        filter_graph.configure()

        video = out.add_stream("libx264", rate=FRAME_RATE, options=ENCODER_OPTS.copy())
        video.width = TARGET_WIDTH
        video.height = TARGET_HEIGHT
        video.pix_fmt = "yuv420p"
        video.time_base = TIME_BASE
        video.codec_context.time_base = TIME_BASE
        video.codec_context.thread_count = threads
        video.codec_context.sample_aspect_ratio = Fraction(1, 1)

        def drain():
            while True:
                try:
                    frame = sink.pull()
                except (av.error.BlockingIOError, av.error.EOFError):
                    return
                out.mux(video.encode(frame))

        for frame in inp.decode(stream):
            src.push(frame)
            drain()
        src.push(None)
        drain()
        out.mux(video.encode(None))
