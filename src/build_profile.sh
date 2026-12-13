#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cache="${DJ_PROFILE_HOME:-${DJ_STUDY_HOME:-$HOME/.cache/dj-course}/profile-ffmpeg}"
mkdir -p "$cache/sources"
cache=$(cd "$cache" && pwd)
ffmpeg_archive=ffmpeg-7.0.2.tar.xz
x264_archive=x264_0.164.3108+git31e19f9.orig.tar.gz
nasm_archive=nasm_2.16.01-1_amd64.deb

fetch() {
    local url=$1 target=$2 checksum=$3 mirror=${4:-} pending="$2.part.$$"
    if [[ ! -f "$target" ]]; then
        if ! curl -fsSL --connect-timeout 12 --max-time 300 --speed-limit 50000 --speed-time 12 "$url" -o "$pending"; then
            test -n "$mirror"
            curl -fsSL --retry 1 --connect-timeout 15 --max-time 300 "$mirror" -o "$pending"
        fi
        printf '%s  %s\n' "$checksum" "$pending" | sha256sum --check
        mv -- "$pending" "$target"
    fi
    printf '%s  %s\n' "$checksum" "$target" | sha256sum --check
}

fetch "https://ffmpeg.org/releases/$ffmpeg_archive" "$cache/sources/$ffmpeg_archive" \
    8646515b638a3ad303e23af6a3587734447cb8fc0a0c064ecdb8e95c4fd8b389 \
    "https://distfiles.macports.org/ffmpeg/$ffmpeg_archive"
fetch "https://deb.debian.org/debian/pool/main/x/x264/$x264_archive" "$cache/sources/$x264_archive" \
    41606cb8e788a7f8c4514290646d4ba5c7bc68d9e1ccd1a73f446a90546913eb
if ! command -v nasm >/dev/null; then
    fetch "https://deb.debian.org/debian/pool/main/n/nasm/$nasm_archive" "$cache/sources/$nasm_archive" \
        0180693ad5d2da8b36e7d73b9b596dc3e9f900238e3de699976c0576875b878f
    dpkg-deb -x "$cache/sources/$nasm_archive" "$cache/nasm"
    export PATH="$cache/nasm/usr/bin:$PATH"
fi
if [[ "${1:-}" == '--fetch-only' ]]; then
    exit 0
fi

build_id=$(cat "$here/build_profile.sh" "$here/vf_djbox.c" "$here/box2.c" | sha256sum | cut -c1-16)
build="$cache/$build_id"
if [[ ! -f "$build/built" ]]; then
    mkdir -p "$build/x264" "$build/ffmpeg"
    tar -xf "$cache/sources/$x264_archive" --strip-components=1 -C "$build/x264"
    tar -xf "$cache/sources/$ffmpeg_archive" --strip-components=1 -C "$build/ffmpeg"
    cp "$here/vf_djbox.c" "$build/ffmpeg/libavfilter/vf_djbox.c"
    cp "$here/box2.c" "$build/ffmpeg/libavfilter/djbox_kernel.h"
    sed -i '/extern const AVFilter ff_vf_drawbox;/a extern const AVFilter ff_vf_djbox;' "$build/ffmpeg/libavfilter/allfilters.c"
    printf '\nOBJS-$(CONFIG_DJBOX_FILTER) += vf_djbox.o\n' >> "$build/ffmpeg/libavfilter/Makefile"
    flags='-O3 -g3 -fno-omit-frame-pointer'
    build_log="$build/x264-build.log"
    trap 'tail -n 18 "$build_log" >&2' ERR
    (
        cd "$build/x264"
        set -x
        ./configure --prefix="$build/prefix" --enable-static --enable-pic --disable-cli --disable-opencl \
            --extra-cflags="$flags"
        make -j "${DJ_BUILD_JOBS:-12}" V=1
        make install
    ) > "$build_log" 2>&1
    build_log="$build/ffmpeg-build.log"
    (
        cd "$build/ffmpeg"
        export PKG_CONFIG_PATH="$build/prefix/lib/pkgconfig"
        set -x
        ./configure --disable-everything --disable-autodetect --disable-network --disable-doc \
            --disable-ffplay --disable-ffprobe --enable-ffmpeg --enable-gpl --enable-libx264 \
            --pkg-config-flags=--static \
            --enable-demuxer=mov --enable-muxer=mp4 --enable-decoder=h264 --enable-encoder=libx264 \
            --enable-parser=h264 --enable-protocol=file,pipe --enable-swscale \
            --enable-filter=scale,pad,setsar,format,buffer,buffersink,null,transpose,hflip,vflip,djbox \
            --optflags='-O3 -fno-math-errno -fno-signed-zeros -fno-tree-vectorize -fno-omit-frame-pointer' \
            --enable-debug=3 --disable-stripping --extra-cflags="$flags"
        make -j "${DJ_BUILD_JOBS:-12}" V=1 ffmpeg
    ) > "$build_log" 2>&1
    trap - ERR
    touch "$build/built"
fi
test -x "$build/ffmpeg/ffmpeg"
printf '%s\n' "$build/ffmpeg/ffmpeg" > "$cache/current-binary.txt"
printf '%s\n' "$build/ffmpeg/ffmpeg"
