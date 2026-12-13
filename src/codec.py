"""Common FFmpeg output contract and an independently timed libav path."""

import subprocess
import time
from collections import defaultdict
from fractions import Fraction

import av

RATE = Fraction(24, 1)
TIME_BASE = Fraction(1, 12288)
WIDTH, HEIGHT = 640, 384
PAD = "w=640:h=384:x=trunc((ow-iw)/4)*2:y=trunc((oh-ih)/4)*2:color=black"


def scale_expression(scaler):
    return f"w=640:h=360:flags={scaler}:force_original_aspect_ratio=decrease:force_divisible_by=2"


def ffmpeg_argv(binary, source, target, threads, scaler="bicubic"):
    decoder, filtering, encoder = threads
    return [
        binary, "-nostdin", "-hide_banner", "-v", "error", "-y", "-threads:v", str(decoder),
        "-i", str(source), "-filter_threads", str(filtering), "-map", "0:v:0",
        "-vf", f"scale={scale_expression(scaler)},pad={PAD},setsar=1", "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "0", "-threads:v", str(encoder),
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-enc_time_base", "1:12288", str(target),
    ]


def invoke_ffmpeg(command):
    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))


def open_graph(stream, scaler, filter_threads):
    graph = av.filter.Graph()
    source = graph.add_buffer(template=stream)
    scale = graph.add("scale", scale_expression(scaler) + f":threads={filter_threads}")
    pad = graph.add("pad", PAD)
    aspect = graph.add("setsar", "1")
    output = graph.add("buffersink")
    graph.link_nodes(source, scale, pad, aspect, output)
    graph.configure()
    return graph


def drain(graph):
    frames = []
    while True:
        try:
            frames.append(graph.vpull())
        except (av.error.EOFError, av.error.BlockingIOError):
            return frames


def through_libav(source, target, threads, scaler, native_kernel=None):
    """Use serial API barriers for timing, preserving external x264 lossless semantics."""
    decoder_threads, filter_threads, encoder_threads = threads
    stage = defaultdict(float)

    def timed(name, function, *args):
        start = time.perf_counter()
        result = function(*args)
        stage[name] += time.perf_counter() - start
        return result

    start = time.perf_counter()
    with av.open(str(source)) as data, av.open(str(target), "w", format="mp4") as output:
        stream = data.streams.video[0]
        if stream.average_rate != RATE or stream.codec_context.format.name != "yuv420p":
            raise ValueError("Expected prepared 24 fps YUV420p input")
        stream.codec_context.thread_count = decoder_threads or 1
        stream.codec_context.thread_type = "AUTO"
        graph = None if native_kernel else open_graph(stream, scaler, filter_threads or 1)
        encoder = output.add_stream("libx264", rate=RATE, options={"preset": "veryfast", "crf": "0"})
        encoder.width, encoder.height, encoder.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        encoder.time_base = TIME_BASE
        encoder.codec_context.time_base = TIME_BASE
        encoder.codec_context.thread_count = encoder_threads or 1
        encoder.codec_context.sample_aspect_ratio = Fraction(1, 1)
        stage["setup"] += time.perf_counter() - start

        def send_to_encoder(frames):
            for frame in frames:
                packets = timed("encode", encoder.encode, frame)
                timed("mux", output.mux, packets)

        iterator = iter(data.demux(stream))
        while True:
            packet = timed("demux", next, iterator, None)
            if packet is None:
                break
            for frame in timed("decode", packet.decode):
                if native_kernel:
                    filtered = [timed("filter", native_kernel, frame)]
                else:
                    timed("filter", graph.vpush, frame)
                    filtered = timed("filter", drain, graph)
                send_to_encoder(filtered)
        if graph:
            timed("filter", graph.vpush, None)
            send_to_encoder(timed("filter", drain, graph))
        timed("mux", output.mux, timed("encode", encoder.encode, None))
        closing = time.perf_counter()
    stage["finalize"] = time.perf_counter() - closing
    return dict(stage)
