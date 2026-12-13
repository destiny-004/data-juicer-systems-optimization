#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HAVE_X86 1
#else
#define HAVE_X86 0
#endif

static void scalar_row(const uint8_t *top, const uint8_t *bottom, uint8_t *dst, int first, int width)
{
    for (int x = first; x < width; ++x) {
        unsigned sum = top[2*x] + top[2*x+1] + bottom[2*x] + bottom[2*x+1];
        dst[x] = (uint8_t)((sum + 2) / 4);
    }
}

#if HAVE_X86
__attribute__((target("avx2")))
static void vector_row(const uint8_t *top, const uint8_t *bottom, uint8_t *dst, int width)
{
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i round = _mm256_set1_epi16(2);
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        const __m256i a = _mm256_loadu_si256((const __m256i *)(top + 2*x));
        const __m256i b = _mm256_loadu_si256((const __m256i *)(bottom + 2*x));
        const __m256i a_pairs = _mm256_maddubs_epi16(a, ones);
        const __m256i b_pairs = _mm256_maddubs_epi16(b, ones);
        const __m256i total = _mm256_srli_epi16(
            _mm256_add_epi16(_mm256_add_epi16(a_pairs, b_pairs), round), 2
        );
        const __m128i lo = _mm256_castsi256_si128(total);
        const __m128i hi = _mm256_extracti128_si256(total, 1);
        _mm_storeu_si128((__m128i *)(dst + x), _mm_packus_epi16(lo, hi));
    }
    scalar_row(top, bottom, dst, x, width);
}
#endif

int has_avx2(void)
{
#if HAVE_X86
    return __builtin_cpu_supports("avx2") != 0;
#else
    return 0;
#endif
}

void box2_letterbox(const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst, ptrdiff_t dst_stride,
                    int width, int image_height, int canvas_height, uint8_t black, int use_vector)
{
    const int pad_top = (canvas_height - image_height) / 2;
    for (int y = 0; y < pad_top; ++y)
        memset(dst + y * dst_stride, black, width);
    for (int y = 0; y < image_height; ++y) {
        const uint8_t *top = src + 2*y * src_stride;
        const uint8_t *bottom = top + src_stride;
        uint8_t *row = dst + (pad_top + y) * dst_stride;
#if HAVE_X86
        if (use_vector) {
            vector_row(top, bottom, row, width);
        } else
#endif
        {
            scalar_row(top, bottom, row, 0, width);
        }
    }
    for (int y = pad_top + image_height; y < canvas_height; ++y)
        memset(dst + y * dst_stride, black, width);
}
