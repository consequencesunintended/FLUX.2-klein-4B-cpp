#include "image.h"

#include <algorithm>
#include <cmath>

static double lanczos3(double x) {
    if (x == 0.0) {
        return 1.0;
    }
    if (std::fabs(x) >= 3.0) {
        return 0.0;
    }
    const double p = x * 3.14159265358979323846;
    return 3.0 * std::sin(p) * std::sin(p / 3.0) / (p * p);
}

// Resamples n_in pixels into n_out pixels along one axis of an RGB image. `stride` is the distance in pixels
// between neighbours on that axis, `line` the distance between the n_lines independent lines.
static void resample_axis(const uint8_t * src, uint8_t * dst, int n_in, int n_out, int n_lines,
                          size_t src_stride, size_t src_line, size_t dst_stride, size_t dst_line) {
    const double scale        = (double) n_in / n_out;
    const double filter_scale = std::max(scale, 1.0);
    const double support      = 3.0 * filter_scale;

    std::vector<double> weights;
    for (int o = 0; o < n_out; o++) {
        const double center = (o + 0.5) * scale;
        const int    lo     = std::max(0, (int) (center - support + 0.5));
        const int    hi     = std::min(n_in, (int) (center + support + 0.5));

        weights.assign(hi - lo, 0.0);
        double sum = 0.0;
        for (int i = lo; i < hi; i++) {
            sum += weights[i - lo] = lanczos3((i - center + 0.5) / filter_scale);
        }
        for (int l = 0; l < n_lines; l++) {
            for (int c = 0; c < 3; c++) {
                double v = 0.0;
                for (int i = lo; i < hi; i++) {
                    v += weights[i - lo] * src[(l * src_line + i * src_stride) * 3 + c];
                }
                dst[(l * dst_line + o * dst_stride) * 3 + c] =
                    (uint8_t) std::min(255.0, std::max(0.0, std::floor(v / sum + 0.5)));
            }
        }
    }
}

image_u8 image_resize_lanczos(const image_u8 & src, int w, int h) {
    image_u8 tmp { w, src.h, std::vector<uint8_t>((size_t) w * src.h * 3) };
    resample_axis(src.rgb.data(), tmp.rgb.data(), src.w, w, src.h, 1, src.w, 1, w);

    image_u8 dst { w, h, std::vector<uint8_t>((size_t) w * h * 3) };
    resample_axis(tmp.rgb.data(), dst.rgb.data(), src.h, h, w, w, 1, w, 1);
    return dst;
}

image_u8 image_prepare_reference(const flux2_image & src) {
    image_u8 img { src.width, src.height,
                   std::vector<uint8_t>(src.data, src.data + (size_t) src.width * src.height * 3) };

    const double max_area = 1024.0 * 1024.0;
    const double area     = (double) img.w * img.h;
    if (area > max_area) {
        const double scale = std::sqrt(max_area / area);
        img = image_resize_lanczos(img, (int) (img.w * scale), (int) (img.h * scale));
    }

    image_u8 out;
    out.w = img.w / 16 * 16;
    out.h = img.h / 16 * 16;
    out.rgb.resize((size_t) out.w * out.h * 3);
    const int left = (img.w - out.w) / 2;
    const int top  = (img.h - out.h) / 2;
    for (int y = 0; y < out.h; y++) {
        const uint8_t * row = img.rgb.data() + ((size_t) (y + top) * img.w + left) * 3;
        std::copy(row, row + (size_t) out.w * 3, out.rgb.data() + (size_t) y * out.w * 3);
    }
    return out;
}
