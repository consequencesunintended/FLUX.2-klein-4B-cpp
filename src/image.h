#pragma once

#include "flux2.h"

#include <cstdint>
#include <vector>

struct image_u8 {
    int                  w = 0;
    int                  h = 0;
    std::vector<uint8_t> rgb;
};

// antialiased Lanczos resize, same algorithm as Pillow
image_u8 image_resize_lanczos(const image_u8 & src, int w, int h);

// Shrink to at most 1024x1024 pixels in area, then center-crop to multiples of 16
image_u8 image_prepare_reference(const flux2_image & src);
