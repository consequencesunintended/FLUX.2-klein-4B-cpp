#include "flux2.h"
#include "ggml.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static void usage(const char * argv0) {
    fprintf(stderr,
            "usage: %s -m MODEL.gguf -p PROMPT [options]\n"
            "\n"
            "  -m, --model FILE     model converted with flux2-convert\n"
            "  -p, --prompt TEXT    what to generate, or how to edit the input images\n"
            "  -i, --image FILE     input image to edit, repeat for several references\n"
            "  -o, --output FILE    output .png, .jpg or .bmp (default: output.png)\n"
            "  -W, --width N        output width  (default: first input image, or 1024)\n"
            "  -H, --height N       output height (default: first input image, or 1024)\n"
            "  -s, --seed N         random seed (default: random)\n"
            "      --steps N        denoising steps (default: 4)\n"
            "  -t, --threads N      CPU threads (default: all)\n"
            "      --cpu            do not use the GPU\n"
            "      --no-flash-attn  use plain attention, a workaround for GPU driver problems\n"
            "  -h, --help           show this help\n",
            argv0);
}

static bool ends_with(const std::string & s, const char * suffix) {
    const std::string e = suffix;
    return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0;
}

static bool save_image(const std::string & path, const flux2_image & img) {
    if (ends_with(path, ".jpg") || ends_with(path, ".jpeg")) {
        return stbi_write_jpg(path.c_str(), img.width, img.height, 3, img.data, 95) != 0;
    }
    if (ends_with(path, ".bmp")) {
        return stbi_write_bmp(path.c_str(), img.width, img.height, 3, img.data) != 0;
    }
    return stbi_write_png(path.c_str(), img.width, img.height, 3, img.data, img.width * 3) != 0;
}

// ggml reports every tensor it rearranges, only show problems
static void log_problems(ggml_log_level level, const char * text, void *) {
    static bool show = false;
    if (level != GGML_LOG_LEVEL_CONT) {
        show = level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR;
    }
    if (show) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    ggml_log_set(log_problems, nullptr);

    std::string              model, prompt, output = "output.png";
    std::vector<std::string> inputs;
    flux2_context_params     cparams = flux2_context_default_params();
    flux2_params             params  = flux2_default_params();

    params.seed     = std::random_device{}();
    cparams.verbose = true;

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            usage(argv[0]);
            return 0;
        }
        if (arg == "--cpu") {
            cparams.use_gpu = false;
            continue;
        }
        if (arg == "--no-flash-attn") {
            cparams.flash_attn = false;
            continue;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "error: unknown option or missing value: %s\n\n", arg.c_str());
            usage(argv[0]);
            return 1;
        }
        const char * value   = argv[++i];
        auto         integer = [&]() -> unsigned long long {
            char *                   end = nullptr;
            const unsigned long long v   = strtoull(value, &end, 10);
            if (end == value || *end != '\0' || *value == '-') {
                fprintf(stderr, "error: %s expects a non-negative integer, got '%s'\n", arg.c_str(), value);
                exit(1);
            }
            return v;
        };
        if (arg == "-m" || arg == "--model") {
            model = value;
        } else if (arg == "-p" || arg == "--prompt") {
            prompt = value;
        } else if (arg == "-i" || arg == "--image") {
            inputs.push_back(value);
        } else if (arg == "-o" || arg == "--output") {
            output = value;
        } else if (arg == "-W" || arg == "--width") {
            params.width = (int) integer();
        } else if (arg == "-H" || arg == "--height") {
            params.height = (int) integer();
        } else if (arg == "-s" || arg == "--seed") {
            params.seed = integer();
        } else if (arg == "--steps") {
            params.steps = (int) integer();
        } else if (arg == "-t" || arg == "--threads") {
            cparams.n_threads = (int) integer();
        } else {
            fprintf(stderr, "error: unknown option: %s\n\n", arg.c_str());
            usage(argv[0]);
            return 1;
        }
    }
    if (model.empty() || prompt.empty()) {
        usage(argv[0]);
        return 1;
    }

    std::vector<flux2_image> refs;
    for (const auto & path : inputs) {
        flux2_image img = {};
        int         n   = 0;
        img.data        = stbi_load(path.c_str(), &img.width, &img.height, &n, 3);
        if (!img.data) {
            fprintf(stderr, "error: cannot read image %s: %s\n", path.c_str(), stbi_failure_reason());
            return 1;
        }
        refs.push_back(img);
    }

    flux2_context * ctx = flux2_init(model.c_str(), cparams);
    if (!ctx) {
        return 1;
    }

    params.prompt       = prompt.c_str();
    params.ref_images   = refs.data();
    params.n_ref_images = (int) refs.size();

    flux2_image result = {};
    int         status = 1;
    if (flux2_generate(ctx, &params, &result)) {
        if (save_image(output, result)) {
            printf("saved %s (%dx%d, seed %llu)\n", output.c_str(), result.width, result.height,
                   (unsigned long long) params.seed);
            status = 0;
        } else {
            fprintf(stderr, "error: cannot write %s\n", output.c_str());
        }
        flux2_image_free(&result);
    }

    for (auto & img : refs) {
        stbi_image_free(img.data);
    }
    flux2_free(ctx);
    return status;
}
