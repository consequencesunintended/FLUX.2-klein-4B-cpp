// flux2.cpp - FLUX.2 [klein] inference in plain C/C++ on top of ggml
//
// Usage:
//   flux2_context * ctx = flux2_init("flux2-klein-4b-q8_0.gguf", flux2_context_default_params());
//   flux2_params p = flux2_default_params();
//   p.prompt = "a cat";
//   flux2_image img;
//   if (flux2_generate(ctx, &p, &img)) { ... flux2_image_free(&img); }
//   flux2_free(ctx);

#pragma once

#include <stdbool.h>
#include <stdint.h>

#if defined(_WIN32) && defined(FLUX2_SHARED)
#    ifdef FLUX2_BUILD
#        define FLUX2_API __declspec(dllexport)
#    else
#        define FLUX2_API __declspec(dllimport)
#    endif
#else
#    define FLUX2_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

struct flux2_context;

// 8-bit interleaved RGB
typedef struct flux2_image {
    int       width;
    int       height;
    uint8_t * data; // width * height * 3 bytes
} flux2_image;

typedef struct flux2_context_params {
    int  n_threads;   // CPU threads, <= 0: all hardware threads
    bool use_gpu;     // use the best available GPU backend that was compiled in
    bool flash_attn;  // memory-efficient attention. Turn off if a GPU driver has problems with it
    bool keep_loaded; // keep all networks in memory between calls instead of loading each one only
                      // while it is needed. Faster for repeated calls, needs much more memory
    bool verbose;     // report progress and timings

    // Receives progress (if verbose) and error messages. NULL: print them to stderr
    void (*log_callback)(const char * text, void * user_data);
    void * log_user_data;
} flux2_context_params;

typedef struct flux2_params {
    const char * prompt;

    // Optional reference images. When given, the prompt is an edit instruction.
    const flux2_image * ref_images;
    int                 n_ref_images;

    // Output size, rounded down to a multiple of 16.
    // <= 0: size of the first reference image, or 1024 without one
    int width;
    int height;

    int      steps; // the model is distilled for 4 steps
    uint64_t seed;  // gives the same noise as torch.Generator("cpu").manual_seed(seed) with float32 latents
} flux2_params;

FLUX2_API struct flux2_context_params flux2_context_default_params(void);
FLUX2_API struct flux2_params         flux2_default_params(void);

// Returns NULL on failure. The reason is logged.
FLUX2_API struct flux2_context * flux2_init(const char * model_path, struct flux2_context_params params);
FLUX2_API void                   flux2_free(struct flux2_context * ctx);

// Load all networks now and keep them in memory (sets keep_loaded), or release them again (clears it).
// On a graphics card without enough memory for everything the text encoder is kept in main memory.
// If loading fails, nothing stays loaded and the reason is logged.
FLUX2_API bool flux2_load(struct flux2_context * ctx);
FLUX2_API void flux2_unload(struct flux2_context * ctx);

// True after the operating system stopped or reset the GPU during a computation. The context can only be freed then.
// With Vulkan, the GPU cannot be used again before the program is restarted. With Metal, a new context works.
FLUX2_API bool flux2_gpu_lost(const struct flux2_context * ctx);

// Generate or edit an image. On success, release `out` with flux2_image_free().
// A context must not be used from several threads at the same time.
FLUX2_API bool flux2_generate(struct flux2_context * ctx, const struct flux2_params * params, flux2_image * out);
FLUX2_API void flux2_image_free(flux2_image * image);

#ifdef __cplusplus
}
#endif
