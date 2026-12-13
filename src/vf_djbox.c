/* Fixed-shape area scaler for the controlled video preprocessing recipe. */
#include <stddef.h>
#include <stdint.h>

#include "libavutil/error.h"
#include "libavutil/internal.h"
#include "libavutil/pixfmt.h"
#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "internal.h"
#include "video.h"

#define has_avx2 djbox_has_avx2
#define box2_letterbox djbox_letterbox

int djbox_has_avx2(void);
void djbox_letterbox(const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst, ptrdiff_t dst_stride,
                     int width, int image_height, int full_height, uint8_t pad, int avx2);

#include "djbox_kernel.h"

static int djbox_config(AVFilterLink *outlink)
{
    const AVFilterLink *inlink = outlink->src->inputs[0];
    if (inlink->w != 1280 || inlink->h != 720)
        return AVERROR(EINVAL);
    outlink->w = 640;
    outlink->h = 384;
    outlink->sample_aspect_ratio = (AVRational){1, 1};
    return 0;
}

static int djbox_filter(AVFilterLink *inlink, AVFrame *input)
{
    AVFilterLink *outlink = inlink->dst->outputs[0];
    AVFrame *output;
    int rc;

    if (input->color_range == AVCOL_RANGE_JPEG) {
        av_frame_free(&input);
        return AVERROR(EINVAL);
    }
    output = ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!output) {
        av_frame_free(&input);
        return AVERROR(ENOMEM);
    }
    rc = av_frame_copy_props(output, input);
    if (rc < 0) {
        av_frame_free(&input);
        av_frame_free(&output);
        return rc;
    }
    for (int plane = 0; plane < 3; ++plane) {
        int shift = plane != 0;
        djbox_letterbox(input->data[plane], input->linesize[plane], output->data[plane], output->linesize[plane],
                        640 >> shift, 360 >> shift, 384 >> shift, shift ? 128 : 16, djbox_has_avx2());
    }
    output->sample_aspect_ratio = (AVRational){1, 1};
    av_frame_free(&input);
    return ff_filter_frame(outlink, output);
}

static const AVFilterPad djbox_inputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .filter_frame = djbox_filter },
};

static const AVFilterPad djbox_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .config_props = djbox_config },
};

const AVFilter ff_vf_djbox = {
    .name = "djbox",
    .description = NULL_IF_CONFIG_SMALL("Fixed 2x area downsample with padded YUV420p output."),
    FILTER_INPUTS(djbox_inputs),
    FILTER_OUTPUTS(djbox_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_YUV420P),
};
