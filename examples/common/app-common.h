// Parts that the Windows and the Mac app share
#pragma once

#include "convert.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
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

// curl arguments besides the output file and the URL. A connection that hangs for a minute is given up
#define CURL_ARGS "-fsSL", "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "60"

// fetch(url, file, range, stop) downloads to a new file, only the bytes "first-last" if range is not empty. It throws if
// that fails or if stop is set meanwhile. Called from several threads at once
using fetch_fn  = std::function<void(const std::string &, const fs::path &, const std::string &, const std::atomic<bool> &)>;
using status_fn = std::function<void(const std::string &)>;

// Downloads one file in blocks over several connections, as servers limit the speed of each.
//
// Finished blocks are appended to "<target>.part" in order and deleted, so an interrupted download continues after
// the last finished block. A "<target>.part" of any size works.
struct file_download {
    fs::path target, part;
    uint64_t size;
    uint64_t block_size  = 64 << 20;
    int      connections = 8;
    int      retry_ms    = 3000; // pause before a failed block is tried again

    file_download(const fs::path & file, uint64_t n_bytes) : target(file), part(file), size(n_bytes) { part += ".part"; }

    uint64_t n_blocks() const { return (size + block_size - 1) / block_size; }
    uint64_t block_bytes(uint64_t i) const { return std::min(size - i * block_size, block_size); }
    fs::path block_path(uint64_t i) const {
        fs::path p = part;
        p += "." + std::to_string(i);
        return p;
    }

    // bytes that are on the disk
    uint64_t have() const {
        if (size_of(target) == size) {
            return size;
        }
        uint64_t       n     = size_of(part);
        const uint64_t first = n / block_size;
        for (uint64_t i = first; i < n_blocks(); i++) {
            const uint64_t block = size_of(block_path(i)), used = i == first ? n % block_size : 0;
            n += block > used ? block - used : 0;
        }
        return std::min(n, size);
    }

    // tick is called from this thread about every second
    void run(const std::string & url, const fetch_fn & fetch, const std::function<void()> & tick) const {
        if (size_of(target) == size) {
            return;
        }
        fs::create_directories(target.parent_path());
        if (size_of(part) > size) {
            fs::remove(part);
        }
        const uint64_t        n = n_blocks(), start = size_of(part) == size ? n : size_of(part) / block_size;
        std::atomic<uint64_t> next { start }, appended { start };
        std::atomic<bool>     stop { false };
        // set when a thread has finished with a block, its file must not be touched before
        std::vector<std::atomic<bool>> ready(n);
        for (auto & x : ready) {
            x = false;
        }
        std::mutex            mutex;
        std::exception_ptr    error;

        auto give_up = [&] {
            std::lock_guard<std::mutex> lock(mutex);
            if (!error) {
                error = std::current_exception();
            }
            stop = true;
        };
        auto pause = [&](int ms) {
            for (; ms > 0 && !stop; ms -= 50) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        };
        auto work = [&] {
            try {
                for (uint64_t i; !stop && (i = next++) < n;) {
                    // do not fill the disk with blocks while an earlier one is slow
                    while (!stop && i >= appended + 4 * (uint64_t) connections) {
                        pause(50);
                    }
                    const fs::path    file  = block_path(i);
                    const std::string range = n == 1 ? "" : std::to_string(i * block_size) + "-" +
                                                            std::to_string(i * block_size + block_bytes(i) - 1);
                    for (int attempt = 1; !stop && size_of(file) != block_bytes(i); attempt++) {
                        try {
                            fetch(url, file, range, stop);
                            if (size_of(file) != block_bytes(i)) {
                                fs::remove(file);
                                throw std::runtime_error("the downloaded file has the wrong size, please try again");
                            }
                        } catch (...) {
                            if (stop || attempt == 5) {
                                throw;
                            }
                            pause(retry_ms * attempt);
                        }
                    }
                    ready[i] = size_of(file) == block_bytes(i);
                }
            } catch (...) {
                give_up();
            }
        };
        std::vector<std::thread> threads;
        try {
            for (uint64_t t = 0; t < std::min<uint64_t>(connections, n - start); t++) {
                threads.emplace_back(work);
            }
            auto last_tick = std::chrono::steady_clock::now();
            while (!stop && appended < n) {
                const uint64_t i = appended;
                if (ready[i]) {
                    append(i);
                    appended++;
                } else {
                    pause(20);
                }
                if (std::chrono::steady_clock::now() - last_tick > std::chrono::seconds(1)) {
                    last_tick = std::chrono::steady_clock::now();
                    tick();
                }
            }
        } catch (...) {
            give_up();
        }
        for (auto & t : threads) {
            t.join();
        }
        if (error) {
            std::rethrow_exception(error);
        }
        fs::rename(part, target);
    }

  private:
    void append(uint64_t i) const {
        const uint64_t    used = size_of(part) - i * block_size; // after an interruption, a part of the block may be there
        std::vector<char> data(block_bytes(i) - used);
        {
            std::ifstream in(block_path(i), std::ios::binary);
            in.seekg((std::streamoff) used);
            std::ofstream out(part, std::ios::binary | std::ios::app);
            if (!in.read(data.data(), (std::streamsize) data.size()) ||
                !out.write(data.data(), (std::streamsize) data.size()).flush()) {
                throw std::runtime_error("cannot write the downloaded file, is the disk full?");
            }
        }
        fs::remove(block_path(i));
    }
};

// Downloads the original weights into `models` and converts them. Returns the path of the model
inline fs::path download_model(const fs::path & models, const fetch_fn & fetch, const status_fn & status) {
    const fs::path dir = models / "download";
    const fs::path out = models / "flux2-klein-4b-q8_0.gguf";
    fs::create_directories(dir);

    uint64_t total = 0, done = 0;
    for (const auto & f : MODEL_FILES) {
        total += f.size;
        done += file_download(dir / f.name, f.size).have();
    }
    const uint64_t needed = total - std::min(done, total) + 8000000000ull;
    if (fs::space(dir).available < needed) {
        throw std::runtime_error("not enough disk space: " + std::to_string(needed / 1000000000 + 1) +
                                 " GB have to be free for the download, 8 GB of it are needed permanently");
    }

    using clock = std::chrono::steady_clock;
    std::deque<std::pair<clock::time_point, uint64_t>> history; // for the speed of the last 10 seconds
    done = 0;
    for (const auto & f : MODEL_FILES) {
        const file_download file(dir / f.name, f.size);
        file.run(std::string("https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/") + f.name, fetch, [&] {
            const uint64_t now = done + file.have();
            history.emplace_back(clock::now(), now);
            if (history.size() > 11) {
                history.pop_front();
            }
            const double seconds = std::chrono::duration<double>(history.back().first - history.front().first).count();
            const double speed   = seconds > 0 && now > history.front().second ? (now - history.front().second) / seconds : 0;
            char         buf[128];
            snprintf(buf, sizeof(buf), "Downloading the model: %.1f of %.1f GB (%.0f MB/s)", now / 1e9, total / 1e9, speed / 1e6);
            status(buf);
        });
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
