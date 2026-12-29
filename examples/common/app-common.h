// Parts that the Windows and the Mac app share
#pragma once

#include "convert.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

// What the library reports about the current image
struct run_log {
    std::string error, device;

    // seconds spent on the current image
    double              loading = 0, prompt = 0, photo = 0, finish = 0, total = 0;
    double              gpu_free = -1;    // lowest free graphics memory in GB
    double              loading_part = 0; // loading since the last completed part, which includes it
    std::vector<double> steps;

    // Takes the times from the messages of the library
    void read_times(const char * text) {
        double t = 0;
        auto   part = [&](double & out) {
            out          = std::max(0.0, t - loading_part);
            loading_part = 0;
        };
        if (sscanf(text, " loaded %*s %*f MB in %lf", &t) == 1) {
            loading += t;
            loading_part += t;
        } else if (sscanf(text, " step %*d/%*d in %lf", &t) == 1) {
            steps.push_back(t);
        } else if (sscanf(text, "encode prompt: %lf", &t) == 1) {
            part(prompt);
        } else if (sscanf(text, "encode images: %lf", &t) == 1) {
            part(photo);
        } else if (strncmp(text, "denoise:", 8) == 0) {
            loading_part = 0;
        } else if (sscanf(text, "decode image: %lf", &t) == 1) {
            part(finish);
        } else if (sscanf(text, "graphics memory: %lf", &t) == 1) {
            gpu_free = t;
        } else if (sscanf(text, "total: %lf", &t) == 1) {
            total = t;
        }
    }

    std::string times() const {
        auto num = [](double t) {
            char buf[32];
            snprintf(buf, sizeof(buf), t < 10 ? "%.2f" : "%.1f", t);
            return std::string(buf);
        };
        std::string s = "Time: " + num(total) + " s (loading " + num(loading) + ", prompt " + num(prompt);
        if (photo > 0) {
            s += ", photo " + num(photo);
        }
        for (size_t i = 0; i < steps.size(); i++) {
            s += (i ? " + " : ", steps ") + num(steps[i]);
        }
        s += ", finishing " + num(finish) + ")";
        if (gpu_free >= 0) {
            s += "\nFree graphics memory: " + num(gpu_free) + " GB at the lowest";
        }
        return s;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// model download

struct remote_file {
    const char * name;
    uint64_t     size;
};

static const remote_file MODEL_FILES[] = {
    { "text_encoder/config.json", 1536 },
    { "text_encoder/model.safetensors.index.json", 32855 },
    { "tokenizer/vocab.json", 2776833 },
    { "tokenizer/merges.txt", 1671853 },
    { "tokenizer/added_tokens.json", 707 },
    { "transformer/config.json", 541 },
    { "vae/diffusion_pytorch_model.safetensors", 168120878 },
    { "text_encoder/model-00002-of-00002.safetensors", 3077766632 },
    { "text_encoder/model-00001-of-00002.safetensors", 4967215360 },
    { "transformer/diffusion_pytorch_model.safetensors", 7751109744 },
};

inline uint64_t size_of(const fs::path & p) {
    std::error_code ec;
    const auto      n = fs::file_size(p, ec);
    return ec ? 0 : (uint64_t) n;
}

// fetch(url, file, tick) downloads to a file, continues it if it exists, and calls tick about every second
using fetch_fn  = std::function<void(const std::string &, const fs::path &, const std::function<void()> &)>;
using status_fn = std::function<void(const std::string &)>;

// Downloads the original weights into `models` and converts them. Returns the path of the model
inline fs::path download_model(const fs::path & models, const fetch_fn & fetch, const status_fn & status) {
    const fs::path dir = models / "download";
    const fs::path out = models / "flux2-klein-4b-q8_0.gguf";
    fs::create_directories(dir);

    uint64_t total = 0, done = 0;
    for (const auto & f : MODEL_FILES) {
        total += f.size;
        done += std::max(size_of(dir / f.name), size_of(dir / (std::string(f.name) + ".part")));
    }
    const uint64_t needed = total - std::min(done, total) + 8000000000ull;
    if (fs::space(dir).available < needed) {
        throw std::runtime_error("not enough disk space: " + std::to_string(needed / 1000000000 + 1) +
                                 " GB have to be free for the download, 8 GB of it are needed permanently");
    }

    done = 0;
    for (const auto & f : MODEL_FILES) {
        const fs::path target = dir / f.name;
        fs::path       part   = target;
        part += ".part";
        fs::create_directories(target.parent_path());
        if (size_of(target) != f.size) {
            if (size_of(part) > f.size) {
                fs::remove(part);
            }
            if (size_of(part) < f.size) {
                fetch(std::string("https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/") + f.name, part,
                      [&] {
                          char buf[128];
                          snprintf(buf, sizeof(buf), "Downloading the model: %.1f of %.1f GB",
                                   (done + size_of(part)) / 1e9, total / 1e9);
                          status(buf);
                      });
            }
            if (size_of(part) != f.size) {
                fs::remove(part);
                throw std::runtime_error("the downloaded file has the wrong size, please try again");
            }
            fs::rename(part, target);
        }
        done += f.size;
    }

    // a temporary name until it is complete, so that a half written model is never used
    fs::path tmp = out;
    tmp += ".tmp";
    flux2_convert(dir.u8string(), tmp.u8string(), GGML_TYPE_Q8_0,
                  std::max(1, (int) std::thread::hardware_concurrency()), [&](int i, int n, const char *) {
                      status("Converting the model: " + std::to_string(i * 100 / n) + "%");
                  });
    fs::rename(tmp, out);
    std::error_code ec;
    fs::remove_all(dir, ec); // only holds what was downloaded above
    return out;
}
