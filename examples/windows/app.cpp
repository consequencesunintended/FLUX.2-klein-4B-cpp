// A small Windows app: type a prompt, optionally add a photo, get an image.
//
// The model is looked up next to the program (*.gguf, or models\*.gguf). If there is none, the app downloads the
// original weights and converts them. Every result is saved to the "output" folder next to the program.

#include <windows.h>

#include <commctrl.h>
#include <commdlg.h>
#include <objidl.h>
#include <shellapi.h>

// GDI+ needs min and max, which NOMINMAX removes
#include <algorithm>
namespace Gdiplus {
using std::max;
using std::min;
}
#include <gdiplus.h>

#include "convert.h"
#include "flux2.h"
#include "image.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

// control ids, also used by the automated test in .github/workflows/windows.yml
enum {
    ID_PROMPT   = 101,
    ID_PHOTO    = 102,
    ID_NO_PHOTO = 103,
    ID_SIZE     = 104,
    ID_GPU      = 105,
    ID_GENERATE = 106,
    ID_MODEL    = 107,
    ID_DOWNLOAD = 108,
    ID_STATUS   = 109,
    ID_PROGRESS = 110,
    ID_OPEN     = 111,
    ID_LOAD     = 112,
};

enum {
    MSG_STATUS = WM_APP + 1, // lParam: std::wstring *
    MSG_DONE,                // lParam: outcome *
};

struct outcome {
    std::wstring error;
    std::wstring times;  // how long each part of the image took
    std::wstring device; // what the image was computed on, e.g. "GPU: NVIDIA GeForce RTX 4070"
    fs::path     image; // set after generating
    fs::path     model; // set after downloading
    bool         loaded = false; // set after loading the model to keep it in memory
};

static HWND                             g_window;
static HWND                             g_prompt, g_photo, g_no_photo, g_size, g_gpu, g_generate, g_model, g_download;
static HWND                             g_status, g_progress, g_open, g_load, g_label_prompt, g_label_size, g_note;
static HFONT                            g_font;
static HANDLE                           g_job; // ends child processes together with the app
static bool                             g_busy;
static fs::path                         g_model_path;
static std::unique_ptr<Gdiplus::Bitmap> g_photo_image, g_result_image;
static RECT                             g_photo_rect, g_result_rect;

#ifdef FLUX2_APP_GPU
static const wchar_t * TITLE = L"FLUX.2 klein - graphics card version (Vulkan)";
#else
static const wchar_t * TITLE = L"FLUX.2 klein - processor version (CPU)";
#endif

static const int SIZES[] = { 512, 768, 1024 };

static std::string to_utf8(const std::wstring & s) {
    std::string out(WideCharToMultiByte(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0, nullptr, nullptr), '\0');
    WideCharToMultiByte(CP_UTF8, 0, s.data(), (int) s.size(), &out[0], (int) out.size(), nullptr, nullptr);
    return out;
}

static std::wstring to_wide(const std::string & s) {
    std::wstring out(MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), &out[0], (int) out.size());
    return out;
}

static std::wstring window_text(HWND h) {
    std::wstring s(GetWindowTextLengthW(h) + 1, L'\0');
    s.resize(GetWindowTextW(h, &s[0], (int) s.size()));
    return s;
}

static fs::path app_dir() {
    std::wstring buf(32768, L'\0');
    buf.resize(GetModuleFileNameW(nullptr, &buf[0], (DWORD) buf.size()));
    return fs::path(buf).parent_path();
}

static int dpi(int v) {
    static const int value = [] {
        HDC       dc = GetDC(nullptr);
        const int d  = GetDeviceCaps(dc, LOGPIXELSX);
        ReleaseDC(nullptr, dc);
        return d;
    }();
    return MulDiv(v, value, 96);
}

static void post_status(const std::wstring & s) { PostMessageW(g_window, MSG_STATUS, 0, (LPARAM) new std::wstring(s)); }

// ---------------------------------------------------------------------------------------------------------------------
// images

static std::unique_ptr<Gdiplus::Bitmap> load_bitmap(const fs::path & path) {
    Gdiplus::Bitmap file(path.c_str());
    if (file.GetLastStatus() != Gdiplus::Ok || file.GetWidth() == 0) {
        return nullptr;
    }
    // phones store photos sideways together with a note on how to turn them
    const UINT size = file.GetPropertyItemSize(PropertyTagOrientation);
    if (size > 0) {
        std::vector<BYTE> buf(size);
        auto *            item = (Gdiplus::PropertyItem *) buf.data();
        if (file.GetPropertyItem(PropertyTagOrientation, size, item) == Gdiplus::Ok &&
            item->type == PropertyTagTypeShort && item->length >= 2) {
            static const Gdiplus::RotateFlipType turns[] = {
                Gdiplus::RotateNoneFlipNone, Gdiplus::RotateNoneFlipX, Gdiplus::Rotate180FlipNone,
                Gdiplus::Rotate180FlipX,     Gdiplus::Rotate90FlipX,   Gdiplus::Rotate90FlipNone,
                Gdiplus::Rotate270FlipX,     Gdiplus::Rotate270FlipNone,
            };
            const USHORT o = *(const USHORT *) item->value;
            if (o >= 1 && o <= 8) {
                file.RotateFlip(turns[o - 1]);
            }
        }
    }
    // a copy, so that the file does not stay locked. Transparent areas become white
    const int w = (int) file.GetWidth(), h = (int) file.GetHeight();
    auto      out = std::make_unique<Gdiplus::Bitmap>(w, h, PixelFormat24bppRGB);
    if (out->GetLastStatus() != Gdiplus::Ok) {
        return nullptr;
    }
    Gdiplus::Graphics g(out.get());
    g.Clear(Gdiplus::Color(255, 255, 255));
    if (g.DrawImage(&file, Gdiplus::Rect(0, 0, w, h), 0, 0, w, h, Gdiplus::UnitPixel) != Gdiplus::Ok) {
        return nullptr;
    }
    return out;
}

static image_u8 to_rgb(Gdiplus::Bitmap & bmp) {
    image_u8 img;
    img.w = (int) bmp.GetWidth();
    img.h = (int) bmp.GetHeight();
    img.rgb.resize((size_t) img.w * img.h * 3);
    Gdiplus::BitmapData data;
    Gdiplus::Rect       all(0, 0, img.w, img.h);
    if (bmp.LockBits(&all, Gdiplus::ImageLockModeRead, PixelFormat24bppRGB, &data) != Gdiplus::Ok) {
        throw std::runtime_error("cannot read the photo");
    }
    for (int y = 0; y < img.h; y++) {
        const BYTE * src = (const BYTE *) data.Scan0 + (ptrdiff_t) y * data.Stride;
        uint8_t *    dst = img.rgb.data() + (size_t) y * img.w * 3;
        for (int x = 0; x < img.w; x++, src += 3, dst += 3) {
            dst[0] = src[2]; // GDI+ stores BGR
            dst[1] = src[1];
            dst[2] = src[0];
        }
    }
    bmp.UnlockBits(&data);
    return img;
}

static void save_png(const flux2_image & img, const fs::path & path) {
    Gdiplus::Bitmap     bmp(img.width, img.height, PixelFormat24bppRGB);
    Gdiplus::BitmapData data;
    Gdiplus::Rect       all(0, 0, img.width, img.height);
    if (bmp.LockBits(&all, Gdiplus::ImageLockModeWrite, PixelFormat24bppRGB, &data) != Gdiplus::Ok) {
        throw std::runtime_error("out of memory");
    }
    for (int y = 0; y < img.height; y++) {
        const uint8_t * src = img.data + (size_t) y * img.width * 3;
        BYTE *          dst = (BYTE *) data.Scan0 + (ptrdiff_t) y * data.Stride;
        for (int x = 0; x < img.width; x++, src += 3, dst += 3) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        }
    }
    bmp.UnlockBits(&data);
    // the PNG encoder that is part of Windows
    static const CLSID png = { 0x557cf406, 0x1a04, 0x11d3, { 0x9a, 0x73, 0x00, 0x00, 0xf8, 0x1e, 0xf3, 0x2e } };
    if (bmp.Save(path.c_str(), &png, nullptr) != Gdiplus::Ok) {
        throw std::runtime_error("cannot write to the output folder, move the app to a folder you can write to");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// model

static fs::path find_model() {
    for (const fs::path & dir : { app_dir(), app_dir() / "models" }) {
        std::error_code ec;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->path().extension() == L".gguf") {
                return it->path();
            }
        }
    }
    return {};
}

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

static uint64_t size_of(const fs::path & p) {
    std::error_code ec;
    const auto      n = fs::file_size(p, ec);
    return ec ? 0 : (uint64_t) n;
}

// curl.exe is part of Windows 10 and later
static void run_curl(const std::wstring & args, const std::function<void()> & tick) {
    wchar_t system[MAX_PATH];
    GetSystemDirectoryW(system, MAX_PATH);
    const std::wstring  exe = std::wstring(system) + L"\\curl.exe";
    std::wstring        cmd = L"\"" + exe + L"\" " + args;
    STARTUPINFOW        si  = { sizeof(si) };
    PROCESS_INFORMATION pi  = {};
    if (!CreateProcessW(exe.c_str(), &cmd[0], nullptr, nullptr, FALSE, CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr,
                        nullptr, &si, &pi)) {
        throw std::runtime_error("cannot start curl.exe, which should be part of Windows 10 and later");
    }
    AssignProcessToJobObject(g_job, pi.hProcess);
    ResumeThread(pi.hThread);
    while (WaitForSingleObject(pi.hProcess, 1000) == WAIT_TIMEOUT) {
        tick();
    }
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (code != 0) {
        throw std::runtime_error("the download was interrupted (curl error " + std::to_string(code) +
                                 "). Press the button again to continue where it stopped");
    }
}

static fs::path download_model() {
    const fs::path models = app_dir() / "models", dir = models / "download";
    const fs::path out    = models / "flux2-klein-4b-q8_0.gguf";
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
        part += L".part";
        fs::create_directories(target.parent_path());
        if (size_of(target) != f.size) {
            if (size_of(part) > f.size) {
                fs::remove(part);
            }
            if (size_of(part) < f.size) {
                const std::wstring url = L"https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/";
                run_curl(L"-fL --retry 5 --retry-delay 3 -C - -o \"" + part.wstring() + L"\" \"" + url +
                             to_wide(f.name) + L"\"",
                         [&] {
                             wchar_t buf[128];
                             swprintf(buf, 128, L"Downloading the model: %.1f of %.1f GB",
                                      (done + size_of(part)) / 1e9, total / 1e9);
                             post_status(buf);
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
    tmp += L".tmp";
    flux2_convert(to_utf8(dir.wstring()), to_utf8(tmp.wstring()), GGML_TYPE_Q8_0,
                  std::max(1, (int) std::thread::hardware_concurrency()), [](int i, int n, const char *) {
                      post_status(L"Converting the model: " + std::to_wstring(i * 100 / n) + L"%");
                  });
    fs::rename(tmp, out);
    std::error_code ec;
    fs::remove_all(dir, ec); // only holds what was downloaded above
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// background work

static void start_work(std::function<void(outcome &)> work) {
    std::thread([work = std::move(work)] {
        SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED); // do not go to sleep meanwhile
        auto * r = new outcome();
        try {
            work(*r);
        } catch (const std::exception & e) {
            r->error = to_wide(e.what());
        }
        SetThreadExecutionState(ES_CONTINUOUS);
        PostMessageW(g_window, MSG_DONE, 0, (LPARAM) r);
    }).detach();
}

struct job {
    std::string prompt, model;
    image_u8    photo; // empty without a photo
    int         size;
    bool        gpu;
};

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

    std::wstring times() const {
        auto num = [](double t) {
            wchar_t buf[32];
            swprintf(buf, 32, t < 10 ? L"%.2f" : L"%.1f", t);
            return std::wstring(buf);
        };
        std::wstring s = L"Time: " + num(total) + L" s (loading " + num(loading) + L", prompt " + num(prompt);
        if (photo > 0) {
            s += L", photo " + num(photo);
        }
        for (size_t i = 0; i < steps.size(); i++) {
            s += (i ? L" + " : L", steps ") + num(steps[i]);
        }
        s += L", finishing " + num(finish) + L")";
        if (gpu_free >= 0) {
            s += L"\nFree graphics memory: " + num(gpu_free) + L" GB at the lowest";
        }
        return s;
    }
};

// Only one background job runs at a time. It owns these while g_busy is set, the window does otherwise
using context_ptr = std::unique_ptr<flux2_context, void (*)(flux2_context *)>;
static context_ptr g_ctx(nullptr, flux2_free); // set while the model is kept in memory
static run_log     g_log;
static bool        g_gpu_lost; // the graphics card was reset, only a restart brings it back

static void on_log(const char * text, void *) {
    const std::string  s      = text;
    static const char  prefix[] = "flux2: error: ";
    int                step = 0, steps = 0;
    g_log.read_times(text);
    if (s.rfind(prefix, 0) == 0) {
        g_log.error = s.substr(strlen(prefix));
    } else if (s.rfind("using ", 0) == 0) {
        g_log.device = s.substr(6, s.find('\n') - 6);
    } else if (sscanf(text, " step %d/%d", &step, &steps) == 2) {
        post_status(step < steps ? L"Creating the image: step " + std::to_wstring(step + 1) + L" of " +
                                       std::to_wstring(steps)
                                 : std::wstring(L"Finishing the image..."));
    } else if (s.rfind("encode prompt:", 0) == 0) {
        post_status(L"Creating the image: step 1 of 4");
    }
}

static const char * GPU_LOST =
    "Windows reset the graphics card because it did not respond in time. Please close and reopen the app, then try a "
    "smaller size, unload the model, or untick \"Use graphics card\"";

static context_ptr open_model(const std::string & path, bool gpu) {
    if (gpu && g_gpu_lost) {
        throw std::runtime_error(GPU_LOST);
    }
    flux2_context_params cp = flux2_context_default_params();
    cp.use_gpu              = gpu;
    cp.verbose              = true;
    cp.log_callback         = on_log;
    g_log                   = {};
    context_ptr ctx(flux2_init(path.c_str(), cp), flux2_free);
    if (!ctx) {
        throw std::runtime_error(g_log.error);
    }
    return ctx;
}

static void load_model(const std::string & path, bool gpu, outcome & result) {
    post_status(L"Loading the model...");
    context_ptr ctx = open_model(path, gpu);
    if (!flux2_load(ctx.get())) {
        if (flux2_gpu_lost(ctx.get())) {
            g_gpu_lost = true;
            throw std::runtime_error(GPU_LOST);
        }
        throw std::runtime_error(g_log.error + "There may not be enough memory to keep the model loaded. "
                                               "Creating images without loading it first needs less.");
    }
    g_ctx         = std::move(ctx);
    result.loaded = true;
    result.device = to_wide(g_log.device);
}

static void generate(const job & j, outcome & result) {
    // use the model that is in memory, or open it just for this image
    context_ptr     temporary(nullptr, flux2_free);
    flux2_context * ctx = g_ctx.get();
    if (!ctx) {
        temporary = open_model(j.model, j.gpu);
        ctx       = temporary.get();
    }
    const std::string device = g_log.device;
    g_log                    = {};
    g_log.device             = device;
    post_status(L"Reading the prompt...\nRunning on " + to_wide(g_log.device));

    flux2_params p = flux2_default_params();
    p.prompt       = j.prompt.c_str();
    p.width        = j.size;
    p.height       = j.size;
    p.seed         = std::random_device {}();

    image_u8    photo = j.photo;
    flux2_image ref   = {};
    if (!photo.rgb.empty()) {
        // keep the shape of the photo, but limit its area to the chosen size
        const double scale = j.size / sqrt((double) photo.w * photo.h);
        if (scale < 1.0) {
            photo = image_resize_lanczos(photo, std::max(1, (int) (photo.w * scale)),
                                         std::max(1, (int) (photo.h * scale)));
        }
        ref            = { photo.w, photo.h, photo.rgb.data() };
        p.ref_images   = &ref;
        p.n_ref_images = 1;
        p.width        = 0; // same as the photo
        p.height       = 0;
    }

    flux2_image img = {};
    if (!flux2_generate(ctx, &p, &img)) {
        if (flux2_gpu_lost(ctx)) {
            g_gpu_lost = true;
            g_ctx.reset();
            throw std::runtime_error(GPU_LOST);
        }
        throw std::runtime_error(g_log.error.empty() ? "unknown error" : g_log.error);
    }
    std::unique_ptr<flux2_image, void (*)(flux2_image *)> guard(&img, flux2_image_free);

    SYSTEMTIME t;
    GetLocalTime(&t);
    wchar_t name[64];
    swprintf(name, 64, L"%04d-%02d-%02d %02d-%02d-%02d.png", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
    const fs::path dir = app_dir() / "output";
    fs::create_directories(dir);
    save_png(img, dir / name);
    result.image  = dir / name;
    result.times  = g_log.times();
    result.device = to_wide(g_log.device);
}

// ---------------------------------------------------------------------------------------------------------------------
// window

static void update_controls() {
    const bool has_model = !g_model_path.empty();
    const bool loaded    = !g_busy && g_ctx;
    for (HWND h : { g_prompt, g_photo, g_size, g_load }) {
        EnableWindow(h, !g_busy);
    }
    // these apply when the model is loaded
    EnableWindow(g_model, !g_busy && !loaded);
    EnableWindow(g_gpu, !g_busy && !loaded);
    if (!g_busy) {
        wchar_t text[96];
        swprintf(text, 96, L"Load model (keeps %.1f GB in memory)", size_of(g_model_path) / 1e9);
        SetWindowTextW(g_load, loaded ? L"Unload model (frees the memory)" : text);
    }
    ShowWindow(g_load, has_model ? SW_SHOW : SW_HIDE);
    EnableWindow(g_no_photo, !g_busy && g_photo_image);
    EnableWindow(g_generate, !g_busy && has_model);
    EnableWindow(g_open, g_result_image != nullptr);
    EnableWindow(g_download, !g_busy);
    ShowWindow(g_download, has_model ? SW_HIDE : SW_SHOW);
    ShowWindow(g_generate, has_model ? SW_SHOW : SW_HIDE);
    ShowWindow(g_note, has_model ? SW_HIDE : SW_SHOW);
    ShowWindow(g_progress, g_busy ? SW_SHOW : SW_HIDE);
    SendMessageW(g_progress, PBM_SETMARQUEE, g_busy, 30);
    SetWindowTextW(g_generate, g_photo_image ? L"Edit photo" : L"Create image");
    SetWindowTextW(g_label_prompt, g_photo_image ? L"How should the photo be changed?" : L"What should the image show?");
    InvalidateRect(g_window, nullptr, FALSE);
}

static void set_photo(const fs::path & path) {
    auto bmp = load_bitmap(path);
    if (!bmp) {
        MessageBoxW(g_window, L"This file cannot be opened. Please use a JPG, PNG or BMP image.", L"FLUX.2 klein",
                    MB_ICONWARNING);
        return;
    }
    g_photo_image = std::move(bmp);
    update_controls();
}

static fs::path ask_file(const wchar_t * filter) {
    wchar_t       path[32768] = L"";
    OPENFILENAMEW o           = { sizeof(o) };
    o.hwndOwner               = g_window;
    o.lpstrFilter             = filter;
    o.lpstrFile               = path;
    o.nMaxFile                = 32768;
    o.Flags                   = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR | OFN_HIDEREADONLY;
    return GetOpenFileNameW(&o) ? fs::path(path) : fs::path();
}

static void on_generate() {
    job          j;
    std::wstring prompt = window_text(g_prompt);
    if (prompt.find_first_not_of(L" \r\n\t") == std::wstring::npos) {
        SetWindowTextW(g_status, L"Please type a prompt first.");
        SetFocus(g_prompt);
        return;
    }
    prompt.erase(std::remove(prompt.begin(), prompt.end(), L'\r'), prompt.end());
    j.prompt = to_utf8(prompt);
    j.model  = to_utf8(g_model_path.wstring());
    j.size   = SIZES[std::max(0, (int) SendMessageW(g_size, CB_GETCURSEL, 0, 0))];
    j.gpu    = SendMessageW(g_gpu, BM_GETCHECK, 0, 0) == BST_CHECKED;
    try {
        if (g_photo_image) {
            j.photo = to_rgb(*g_photo_image);
        }
    } catch (const std::exception & e) {
        SetWindowTextW(g_status, to_wide(e.what()).c_str());
        return;
    }
    g_busy = true;
    update_controls();
    start_work([j = std::move(j)](outcome & r) { generate(j, r); });
}

static void on_done(std::unique_ptr<outcome> r) {
    g_busy = false;
    if (!r->error.empty()) {
        SetWindowTextW(g_status, (L"Error: " + r->error).c_str());
    } else if (!r->model.empty()) {
        g_model_path = r->model;
        SetWindowTextW(g_status, L"The model is ready.");
    } else if (r->loaded) {
        SetWindowTextW(g_status, (L"The model is loaded and stays in memory.\nRunning on " + r->device).c_str());
    } else {
        g_result_image = load_bitmap(r->image);
        SetWindowTextW(g_status, (L"Saved as output\\" + r->image.filename().wstring() + L"\nMade on " + r->device + L"\n" +
                                  r->times).c_str());
    }
    update_controls();
}

static HWND add(const wchar_t * cls, const wchar_t * text, DWORD style, int id, DWORD ex = 0) {
    HWND h = CreateWindowExW(ex, cls, text, WS_CHILD | WS_VISIBLE | style, 0, 0, 10, 10, g_window,
                             (HMENU) (INT_PTR) id, GetModuleHandleW(nullptr), nullptr);
    SendMessageW(h, WM_SETFONT, (WPARAM) g_font, TRUE);
    return h;
}

static void create_controls() {
    NONCLIENTMETRICSW m = { sizeof(m) };
    SystemParametersInfoW(SPI_GETNONCLIENTMETRICS, sizeof(m), &m, 0);
    g_font = CreateFontIndirectW(&m.lfMessageFont);

    g_label_prompt = add(L"STATIC", L"", 0, 0);
    g_prompt   = add(L"EDIT", L"", WS_TABSTOP | WS_VSCROLL | ES_MULTILINE | ES_WANTRETURN, ID_PROMPT, WS_EX_CLIENTEDGE);
    g_photo    = add(L"BUTTON", L"Choose photo...", WS_TABSTOP, ID_PHOTO);
    g_no_photo = add(L"BUTTON", L"Remove photo", WS_TABSTOP, ID_NO_PHOTO);
    g_label_size = add(L"STATIC", L"Size", SS_CENTERIMAGE, 0);
    g_size       = add(L"COMBOBOX", L"", WS_TABSTOP | CBS_DROPDOWNLIST, ID_SIZE);
    for (const wchar_t * s : { L"Small (512), fastest", L"Medium (768)", L"Large (1024), slowest" }) {
        SendMessageW(g_size, CB_ADDSTRING, 0, (LPARAM) s);
    }
    SendMessageW(g_size, CB_SETCURSEL, 0, 0);
    g_gpu      = add(L"BUTTON", L"Use graphics card", WS_TABSTOP | BS_AUTOCHECKBOX, ID_GPU);
    g_generate = add(L"BUTTON", L"", WS_TABSTOP | BS_DEFPUSHBUTTON, ID_GENERATE);
    g_download = add(L"BUTTON", L"Download model (16 GB)", WS_TABSTOP, ID_DOWNLOAD);
    g_note     = add(L"STATIC", L"Needed once, with 24 GB of free disk space. 8 GB are kept.", 0, 0);
    g_model    = add(L"BUTTON", L"Choose model file...", WS_TABSTOP, ID_MODEL);
    g_load     = add(L"BUTTON", L"", WS_TABSTOP, ID_LOAD);
    g_open     = add(L"BUTTON", L"Open output folder", WS_TABSTOP, ID_OPEN);
    g_status   = add(L"STATIC", L"", SS_NOPREFIX, ID_STATUS);
    g_progress = add(PROGRESS_CLASSW, L"", PBS_MARQUEE, ID_PROGRESS);
#ifdef FLUX2_APP_GPU
    SendMessageW(g_gpu, BM_SETCHECK, BST_CHECKED, 0);
#else
    DestroyWindow(g_gpu);
    g_gpu = nullptr;
#endif
    SetWindowTextW(g_status, g_model_path.empty() ? L"The model has to be downloaded before the first use." : L"Ready.");
}

static void layout() {
    RECT c;
    GetClientRect(g_window, &c);
    const int m = dpi(12), w = dpi(330), row = dpi(28), half = (w - m) / 2;
    int       y = m;
    auto      place = [&](HWND h, int x, int width, int height) {
        if (h) {
            MoveWindow(h, x, y, width, height, TRUE);
        }
    };
    place(g_label_prompt, m, w, dpi(20));
    y += dpi(22);
    place(g_prompt, m, w, dpi(110));
    y += dpi(110) + m;
    place(g_photo, m, half, row);
    place(g_no_photo, m + half + m, half, row);
    y += row + m;
    // the photo takes the space that is left
    const int below = (row + m) * (g_gpu ? 5 : 4) + dpi(22) + dpi(106) + m * 2;
    const int photo = std::max(dpi(60), (int) c.bottom - y - below);
    g_photo_rect    = { m, y, m + w, y + photo };
    y += photo + m;
    place(g_label_size, m, dpi(50), row);
    place(g_size, m + dpi(50), w - dpi(50), dpi(200));
    y += row + m;
    if (g_gpu) {
        place(g_gpu, m, w, row);
        y += row + m;
    }
    place(g_generate, m, w, row);
    place(g_download, m, w, row);
    y += row + m;
    place(g_load, m, w, row);
    y += row + m;
    place(g_model, m, half, row);
    place(g_open, m + half + m, half, row);
    y += row + m;
    place(g_note, m, w, dpi(18));
    place(g_progress, m, w, dpi(14));
    y += dpi(22);
    place(g_status, m, w, dpi(106));
    g_result_rect = { m + w + m, m, std::max(c.right - m, (LONG) (m + w + m + 1)), std::max(c.bottom - m, (LONG) (m + 1)) };
    InvalidateRect(g_window, nullptr, TRUE);
}

static void draw_image(Gdiplus::Graphics & g, const RECT & r, Gdiplus::Bitmap * bmp, const wchar_t * hint) {
    const int                 w = r.right - r.left, h = r.bottom - r.top;
    const Gdiplus::SolidBrush back(Gdiplus::Color(235, 236, 239));
    g.FillRectangle(&back, (int) r.left, (int) r.top, w, h);
    if (bmp) {
        const double scale = std::min((double) w / bmp->GetWidth(), (double) h / bmp->GetHeight());
        const int    iw    = std::max(1, (int) (bmp->GetWidth() * scale));
        const int    ih    = std::max(1, (int) (bmp->GetHeight() * scale));
        g.SetInterpolationMode(Gdiplus::InterpolationModeHighQualityBicubic);
        g.DrawImage(bmp, (int) r.left + (w - iw) / 2, (int) r.top + (h - ih) / 2, iw, ih);
        return;
    }
    const Gdiplus::Font       font(L"Segoe UI", 10);
    const Gdiplus::SolidBrush text(Gdiplus::Color(90, 94, 102));
    Gdiplus::StringFormat     center;
    center.SetAlignment(Gdiplus::StringAlignmentCenter);
    center.SetLineAlignment(Gdiplus::StringAlignmentCenter);
    g.DrawString(hint, -1, &font, Gdiplus::RectF((float) r.left, (float) r.top, (float) w, (float) h), &center, &text);
}

static LRESULT CALLBACK window_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE:
            g_window = hwnd;
            create_controls();
            DragAcceptFiles(hwnd, TRUE);
            layout();
            update_controls();
            return 0;
        case WM_SIZE:
            layout();
            return 0;
        case WM_GETMINMAXINFO:
            ((MINMAXINFO *) lp)->ptMinTrackSize = { dpi(700), dpi(706) };
            return 0;
        case WM_CTLCOLORSTATIC:
            SetBkMode((HDC) wp, TRANSPARENT);
            return (LRESULT) GetSysColorBrush(COLOR_WINDOW);
        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC         dc = BeginPaint(hwnd, &ps);
            {
                Gdiplus::Graphics g(dc);
                draw_image(g, g_photo_rect, g_photo_image.get(), L"No photo\nDrop one here to edit it");
                draw_image(g, g_result_rect, g_result_image.get(), L"The result appears here");
            }
            EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_DROPFILES: {
            wchar_t path[32768];
            if (DragQueryFileW((HDROP) wp, 0, path, 32768) && !g_busy) {
                set_photo(path);
            }
            DragFinish((HDROP) wp);
            return 0;
        }
        case WM_COMMAND:
            if (g_busy && LOWORD(wp) != ID_OPEN) {
                return 0;
            }
            switch (LOWORD(wp)) {
                case ID_PHOTO: {
                    const fs::path p = ask_file(L"Images\0*.jpg;*.jpeg;*.png;*.bmp;*.gif;*.tif;*.tiff\0All files\0*.*\0");
                    if (!p.empty()) {
                        set_photo(p);
                    }
                    break;
                }
                case ID_NO_PHOTO:
                    g_photo_image.reset();
                    update_controls();
                    break;
                case ID_GENERATE:
                    if (!g_model_path.empty()) {
                        on_generate();
                    }
                    break;
                case ID_LOAD:
                    if (g_ctx) {
                        g_ctx.reset();
                        SetWindowTextW(g_status, L"The model is unloaded.");
                        update_controls();
                    } else if (!g_model_path.empty()) {
                        g_busy = true;
                        update_controls();
                        start_work([path = to_utf8(g_model_path.wstring()),
                                    gpu  = SendMessageW(g_gpu, BM_GETCHECK, 0, 0) == BST_CHECKED](outcome & r) {
                            load_model(path, gpu, r);
                        });
                    }
                    break;
                case ID_MODEL: {
                    const fs::path p = ask_file(L"Converted models (*.gguf)\0*.gguf\0");
                    if (!p.empty()) {
                        g_model_path = p;
                        SetWindowTextW(g_status, (L"Model: " + p.filename().wstring()).c_str());
                        update_controls();
                    }
                    break;
                }
                case ID_DOWNLOAD:
                    g_busy = true;
                    SetWindowTextW(g_status, L"Starting the download...");
                    update_controls();
                    start_work([](outcome & r) { r.model = download_model(); });
                    break;
                case ID_OPEN:
                    ShellExecuteW(hwnd, L"open", (app_dir() / "output").c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                    break;
            }
            return 0;
        case MSG_STATUS: {
            const std::unique_ptr<std::wstring> s((std::wstring *) lp);
            if (g_busy) {
                SetWindowTextW(g_status, s->c_str());
            }
            return 0;
        }
        case MSG_DONE:
            on_done(std::unique_ptr<outcome>((outcome *) lp));
            return 0;
        case WM_CLOSE:
            if (g_busy && MessageBoxW(hwnd, L"The app is still working. Close it anyway?", L"FLUX.2 klein",
                                      MB_YESNO | MB_ICONQUESTION) != IDYES) {
                return 0;
            }
            if (g_busy) {
                TerminateProcess(GetCurrentProcess(), 0); // the computation cannot be interrupted otherwise
            }
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    Gdiplus::GdiplusStartupInput input;
    ULONG_PTR                    gdiplus = 0;
    Gdiplus::GdiplusStartup(&gdiplus, &input, nullptr);
    INITCOMMONCONTROLSEX icc = { sizeof(icc), ICC_PROGRESS_CLASS | ICC_STANDARD_CLASSES };
    InitCommonControlsEx(&icc);

    g_job                                       = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
    limits.BasicLimitInformation.LimitFlags     = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(g_job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));

    g_model_path = find_model();

    WNDCLASSEXW wc   = { sizeof(wc) };
    wc.lpfnWndProc   = window_proc;
    wc.hInstance     = instance;
    wc.hCursor       = LoadCursorW(nullptr, (LPCWSTR) IDC_ARROW);
    wc.hIcon         = LoadIconW(nullptr, (LPCWSTR) IDI_APPLICATION);
    wc.hbrBackground = (HBRUSH) (COLOR_WINDOW + 1);
    wc.lpszClassName = L"flux2-app";
    RegisterClassExW(&wc);
    CreateWindowExW(0, wc.lpszClassName, TITLE, WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT,
                    CW_USEDEFAULT, dpi(980), dpi(786), nullptr, nullptr, instance, nullptr);
    ShowWindow(g_window, show);

    // a photo can also be dropped on the program file
    int     argc = 0;
    LPWSTR * argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv && argc > 1) {
        set_photo(argv[1]);
    }
    LocalFree(argv);

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (!IsDialogMessageW(g_window, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    if (g_gpu_lost) {
        TerminateProcess(GetCurrentProcess(), 0); // the driver cannot be shut down in an orderly way any more
    }
    g_ctx.reset();
    g_photo_image.reset();
    g_result_image.reset();
    Gdiplus::GdiplusShutdown(gdiplus);
    return 0;
}
