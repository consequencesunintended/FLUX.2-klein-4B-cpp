#include "flux2.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "image.h"
#include "tokenizer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

static const int   N_TEXT          = 512;     // prompts are always padded to this length
static const int   TEXT_OUT[3]     = { 9, 18, 27 }; // hidden states that condition the transformer
static const int   LATENT_CHANNELS = 128;     // 32 VAE channels, 2x2 patches
static const int   PATCH_PIXELS    = 16;      // one image token covers 16x16 pixels
static const int   ROPE_AXIS_DIM   = 32;      // 4 axes: image index, row, column, text position
static const int   TIME_DIM        = 256;
static const float NORM_EPS        = 1e-6f;
static const int   MAX_NODES       = 8192;
static const int   LOAD_THREADS    = 4;
static const double GPU_RESERVE    = 4e9;     // bytes needed on the GPU next to the weights for 1024x1024 images

static std::string format(const char * fmt, ...) {
    char    buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return buf;
}

static void emit_log(const flux2_context_params & params, const std::string & text) {
    if (params.log_callback) {
        params.log_callback(text.c_str(), params.log_user_data);
    } else {
        fputs(text.c_str(), stderr);
        fflush(stderr);
    }
}

[[noreturn]] static void fail(const std::string & msg) { throw std::runtime_error(msg); }

// ---------------------------------------------------------------------------------------------------------------------
// model file

// Reads large blocks without the buffering of the standard library, which splits them into small pieces on Windows
class file_reader {
  public:
    explicit file_reader(const std::string & path) : path(path), file(fopen(path.c_str(), "rb"), fclose) {
        if (!file) {
            fail("cannot open " + path);
        }
        setvbuf(file.get(), nullptr, _IONBF, 0);
    }

    void read(void * out, size_t offset, size_t size) {
#ifdef _WIN32
        const bool ok = _fseeki64(file.get(), (int64_t) offset, SEEK_SET) == 0;
#else
        const bool ok = fseeko(file.get(), (off_t) offset, SEEK_SET) == 0;
#endif
        if (!ok || fread(out, 1, size, file.get()) != size) {
            fail("cannot read " + path + ", the file may be incomplete");
        }
    }

  private:
    std::string                              path;
    std::unique_ptr<FILE, int (*)(FILE *)> file;
};

// Weights of one network: text encoder ("te."), transformer ("dit.") or VAE ("vae.")
struct weights {
    std::string                          prefix;
    ggml_context_ptr                     ctx;
    std::vector<ggml_backend_buffer_ptr> buffers;
    std::map<std::string, ggml_tensor *> tensors;

    // If set, the network is only on the GPU while it is used, even with keep_loaded
    bool transient = false;
    // Copy of a transient network in main memory, by offset in the file
    std::map<size_t, std::vector<uint8_t>> ram;

    bool loaded() const { return !buffers.empty(); }

    void unload() {
        tensors.clear();
        buffers.clear();
        ctx.reset();
    }

    ggml_tensor * get(const std::string & name) const {
        const auto it = tensors.find(prefix + name);
        if (it == tensors.end()) {
            fail("the model file has no tensor " + prefix + name);
        }
        return it->second;
    }

    bool has(const std::string & name) const { return tensors.count(prefix + name) != 0; }
};

struct flux2_context {
    flux2_context_params params;
    std::string          path;

    ggml_context_ptr meta; // tensor descriptions, without data
    gguf_context_ptr gguf;

    std::vector<ggml_backend_ptr> backends; // GPU first if there is one, CPU last
    ggml_backend_sched_ptr        sched;

    tokenizer tok;
    weights   te, dit, vae;
    bool      gpu_lost = false;

    // Releasing resources of a GPU that was reset throws from destructors, which ends the program. Leak them instead
    void abandon_gpu() {
        gpu_lost = true;
        for (weights * w : { &te, &dit, &vae }) {
            for (auto & b : w->buffers) {
                (void) b.release();
            }
            w->unload();
        }
        (void) sched.release();
        for (auto & b : backends) {
            (void) b.release();
        }
        backends.clear();
    }

    int   te_layers, te_heads, te_kv_heads, te_head_dim;
    float te_rope_theta, te_norm_eps;
    int   dit_double, dit_single, dit_heads, dit_head_dim;
    float dit_rope_theta;

    void log(const char * fmt, ...) const {
        if (params.verbose) {
            char    buf[512];
            va_list ap;
            va_start(ap, fmt);
            vsnprintf(buf, sizeof(buf), fmt, ap);
            va_end(ap);
            emit_log(params, buf);
        }
    }

    int64_t key(const char * name, gguf_type type) const {
        const int64_t id = gguf_find_key(gguf.get(), name);
        if (id < 0 || gguf_get_kv_type(gguf.get(), id) != type) {
            fail(format("missing metadata '%s', was the model converted with flux2-convert?", name));
        }
        return id;
    }
    int   u32(const char * name) const { return (int) gguf_get_val_u32(gguf.get(), key(name, GGUF_TYPE_UINT32)); }
    float f32(const char * name) const { return gguf_get_val_f32(gguf.get(), key(name, GGUF_TYPE_FLOAT32)); }

    std::vector<std::string> strings(const char * name) const {
        const int64_t id = key(name, GGUF_TYPE_ARRAY);
        if (gguf_get_arr_type(gguf.get(), id) != GGUF_TYPE_STRING) {
            fail(format("metadata '%s' has the wrong type", name));
        }
        std::vector<std::string> out(gguf_get_arr_n(gguf.get(), id));
        for (size_t i = 0; i < out.size(); i++) {
            out[i] = gguf_get_arr_str(gguf.get(), id, i);
        }
        return out;
    }

    void load(weights & w) const;
    void load_all();
    void unload_all();

    std::vector<ggml_tensor *> find_metas(const weights & w) const {
        std::vector<ggml_tensor *> metas;
        for (ggml_tensor * t = ggml_get_first_tensor(meta.get()); t; t = ggml_get_next_tensor(meta.get(), t)) {
            if (strncmp(t->name, w.prefix.c_str(), w.prefix.size()) == 0) {
                metas.push_back(t);
            }
        }
        return metas;
    }

    size_t file_offset(const char * name) const {
        return gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), gguf_find_tensor(gguf.get(), name));
    }

    // Free memory in bytes if the network runs on a graphics card with its own memory, else a negative number
    double gpu_free() const {
        ggml_backend_dev_t dev = ggml_backend_get_device(backends.front().get());
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            return -1;
        }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        return (double) free;
    }
};

// The CPU backend has buffer types that rearrange quantized matrices for faster multiplication.
// Returns one that can multiply with t, or nullptr.
static ggml_backend_buffer_type_t find_repack_buft(ggml_backend_dev_t dev, ggml_tensor * t) {
    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU || !ggml_is_quantized(t->type)) {
        return nullptr;
    }
    auto get_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    if (!get_bufts) {
        return nullptr;
    }
    for (ggml_backend_buffer_type_t * buft = get_bufts(dev); buft && *buft; buft++) {
        ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 4, nullptr, true }));
        ggml_tensor *    a  = ggml_dup_tensor(ctx.get(), t);
        ggml_tensor *    b  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, a->ne[0], N_TEXT);
        ggml_tensor *    op = ggml_mul_mat(ctx.get(), a, b);
        // the check looks at the buffer type of the weight, an empty buffer is enough
        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(*buft, 0));
        a->buffer     = buf.get();
        const bool ok = buf && ggml_backend_dev_supports_op(dev, op);
        a->buffer     = nullptr;
        if (ok) {
            return *buft;
        }
    }
    return nullptr;
}

void flux2_context::load(weights & w) const {
    if (w.loaded()) {
        return;
    }
    const int64_t      t0  = ggml_time_us();
    ggml_backend_t     be  = backends.front().get();
    ggml_backend_dev_t dev = ggml_backend_get_device(be);

    const std::vector<ggml_tensor *> metas = find_metas(w);

    w.ctx.reset(ggml_init({ ggml_tensor_overhead() * (metas.size() + 1), nullptr, true }));
    std::map<ggml_backend_buffer_type_t, std::vector<ggml_tensor *>> by_buft;
    size_t                                                           total = 0;
    for (ggml_tensor * m : metas) {
        ggml_tensor * t = ggml_dup_tensor(w.ctx.get(), m);
        ggml_set_name(t, m->name);
        w.tensors[t->name] = t;
        total += ggml_nbytes(t);

        // the embedding table is read by row and has to keep its layout
        const bool matrix = ggml_n_dims(t) == 2 && !strstr(t->name, "embed_tokens");
        ggml_backend_buffer_type_t buft = matrix ? find_repack_buft(dev, t) : nullptr;
        by_buft[buft ? buft : ggml_backend_get_default_buffer_type(be)].push_back(t);
    }

    for (auto & it : by_buft) {
        // several buffers if the backend limits their size
        const size_t align    = ggml_backend_buft_get_alignment(it.first);
        const size_t max_size = ggml_backend_buft_get_max_size(it.first);
        auto         size_of  = [&](ggml_tensor * t) {
            return GGML_PAD(ggml_backend_buft_get_alloc_size(it.first, t), align);
        };
        for (size_t i = 0; i < it.second.size();) {
            size_t end = i, size = 0;
            while (end < it.second.size() && (end == i || size + size_of(it.second[end]) <= max_size)) {
                size += size_of(it.second[end++]);
            }
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(it.first, size + align);
            if (!buf) {
                w.unload();
                fail(format("cannot allocate %.0f MB on %s", size / 1e6, ggml_backend_buft_name(it.first)));
            }
            w.buffers.emplace_back(buf);
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_tallocr alloc = ggml_tallocr_new(buf);
            for (; i < end; i++) {
                ggml_tallocr_alloc(&alloc, it.second[i]);
            }
        }
    }

    // Several threads read tensors in the order of the file. While one uploads its tensor to the GPU or rearranges it
    // for the CPU, the others keep reading.
    struct item {
        ggml_tensor * t;
        size_t        offset;
    };
    std::vector<item> items;
    for (auto & it : w.tensors) {
        items.push_back({ it.second, file_offset(it.first.c_str()) });
    }
    std::sort(items.begin(), items.end(), [](const item & a, const item & b) { return a.offset < b.offset; });

    std::atomic<size_t> next { 0 };
    std::mutex          mutex; // for the GPU and `error`
    std::exception_ptr  error;
    const bool          on_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
    auto                read   = [&]() {
        try {
            file_reader          file(path);
            std::vector<uint8_t> tmp;
            for (size_t i; (i = next++) < items.size();) {
                ggml_tensor * t    = items[i].t;
                const size_t  size = ggml_nbytes(t);
                if (ggml_backend_buffer_is_host(t->buffer)) {
                    file.read(t->data, items[i].offset, size);
                    continue;
                }
                const auto      in_ram = w.ram.find(items[i].offset);
                const uint8_t * data   = nullptr;
                if (in_ram != w.ram.end()) {
                    data = in_ram->second.data();
                } else {
                    if (tmp.size() < size) {
                        tmp.resize(size);
                    }
                    file.read(tmp.data(), items[i].offset, size);
                    data = tmp.data();
                }
                std::unique_lock<std::mutex> lock(mutex, std::defer_lock);
                if (!on_cpu) {
                    lock.lock();
                }
                ggml_backend_tensor_set(t, data, 0, size);
            }
        } catch (...) {
            next = items.size();
            std::lock_guard<std::mutex> lock(mutex);
            if (!error) {
                error = std::current_exception();
            }
        }
    };
    std::vector<std::thread> threads;
    for (int i = 1; i < LOAD_THREADS; i++) {
        threads.emplace_back(read);
    }
    read();
    for (std::thread & t : threads) {
        t.join();
    }
    if (error) {
        w.unload();
        std::rethrow_exception(error);
    }
    log("  loaded %-4s %5.0f MB in %.2f s\n", w.prefix.c_str(), total / 1e6, (ggml_time_us() - t0) / 1e6);
}

void flux2_context::unload_all() {
    ggml_backend_sched_reset(sched.get());
    for (weights * w : { &te, &dit, &vae }) {
        w->unload();
        w->ram.clear();
        w->transient = false;
    }
}

// Loads the networks to keep them. The text encoder is only needed for a moment. If it would leave too little memory on
// the graphics card, where the system then swaps and everything gets slow, it is kept in main memory instead.
void flux2_context::load_all() {
    load(dit);
    load(vae);
    if (te.loaded() || te.transient) {
        return;
    }
    const std::vector<ggml_tensor *> metas = find_metas(te);
    double                           size  = 0;
    for (const ggml_tensor * t : metas) {
        size += (double) ggml_nbytes(t);
    }
    const double free = gpu_free();
    if (free < 0 || free - size >= GPU_RESERVE) {
        load(te);
        return;
    }
    te.transient = true;
#ifdef __APPLE__
    // CPU and GPU share their memory, a copy would not save any. The file is read again for each image
    return;
#endif
    const int64_t t0 = ggml_time_us();
    file_reader   file(path);
    for (const ggml_tensor * t : metas) {
        const size_t           offset = file_offset(t->name);
        std::vector<uint8_t> & data   = te.ram[offset];
        data.resize(ggml_nbytes(t));
        file.read(data.data(), offset, data.size());
    }
    log("  kept te. in main memory, %.1f s\n", (ggml_time_us() - t0) / 1e6);
}

// ---------------------------------------------------------------------------------------------------------------------
// graph helpers

// The computation failed on the GPU, which cannot be used again with this context
struct gpu_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

static const char * CONV_NAME = "conv";

#ifdef __APPLE__
// Splits the work for the GPU after these operations, so that no part is so long that macOS stops it
static bool split_after(ggml_tensor * t, bool ask, void *) {
    return !ask || t->op == GGML_OP_FLASH_ATTN_EXT || strcmp(t->name, CONV_NAME) == 0;
}
#endif

// A graph together with the data of its inputs
struct graph {
    ggml_context_ptr                                    mem;
    ggml_context *                                      ctx;
    ggml_cgraph *                                       gf;
    std::vector<std::pair<ggml_tensor *, const void *>> inputs;

    graph() {
        mem.reset(ggml_init({ ggml_tensor_overhead() * MAX_NODES + ggml_graph_overhead_custom(MAX_NODES, false),
                              nullptr, true }));
        ctx = mem.get();
        gf  = ggml_new_graph_custom(ctx, MAX_NODES, false);
    }

    // `data` must stay valid until the graph was computed
    ggml_tensor * input(ggml_type type, const void * data, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
        ggml_set_input(t);
        inputs.emplace_back(t, data);
        return t;
    }

    void prepare(const flux2_context & c, ggml_tensor * out) {
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        ggml_backend_sched_reset(c.sched.get());
        if (!ggml_backend_sched_alloc_graph(c.sched.get(), gf)) {
            fail("not enough memory for the computation, try a smaller image");
        }
    }

    // Can run repeatedly after prepare(). All inputs are uploaded each time as their memory is reused.
    void compute(const flux2_context & c, ggml_tensor * out, std::vector<float> & result) {
        for (const auto & in : inputs) {
            if (in.first->buffer) { // null if the graph does not depend on it
                ggml_backend_tensor_set(in.first, in.second, 0, ggml_nbytes(in.first));
            }
        }
        if (ggml_backend_sched_graph_compute(c.sched.get(), gf) != GGML_STATUS_SUCCESS) {
            if (c.backends.size() > 1) {
                throw gpu_error("the GPU stopped the computation");
            }
            fail("computation failed");
        }
        result.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    }
};

static ggml_tensor * linear(ggml_context * ctx, const weights & w, const std::string & name, ggml_tensor * x) {
    x = ggml_mul_mat(ctx, w.get(name + ".weight"), x);
    return w.has(name + ".bias") ? ggml_add(ctx, x, w.get(name + ".bias")) : x;
}

static ggml_tensor * rms_norm(ggml_context * ctx, const weights & w, const std::string & name, ggml_tensor * x,
                              float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w.get(name + ".weight"));
}

// q, k, v: [head_dim, heads, tokens]. Returns [head_dim * heads, tokens]
static ggml_tensor * attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                               ggml_tensor * mask, bool flash) {
    const int64_t dim = q->ne[0] * q->ne[1], n = q->ne[2];
    const float   scale = 1.0f / sqrtf((float) q->ne[0]);
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    if (flash) {
        v = ggml_permute(ctx, v, 0, 2, 1, 3);
        ggml_tensor * x = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(x, GGML_PREC_F32);
        return ggml_reshape_2d(ctx, x, dim, n);
    }
    v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
    ggml_tensor * score = ggml_mul_mat(ctx, k, q);
    ggml_prec_set_acc(score, GGML_PREC_F32);
    ggml_tensor * x = ggml_mul_mat(ctx, v, ggml_soft_max_ext(ctx, score, mask, scale, 0.0f));
    return ggml_cont_2d(ctx, ggml_permute(ctx, x, 0, 2, 1, 3), dim, n);
}

// ---------------------------------------------------------------------------------------------------------------------
// text encoder (Qwen3)

static std::vector<float> encode_prompt(const flux2_context & c, const std::string & prompt) {
    const weights & w = c.te;

    std::vector<int32_t> tokens = c.tok.encode("<|im_start|>user\n" + prompt +
                                               "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    if (tokens.size() > (size_t) N_TEXT) {
        c.log("  the prompt has %zu tokens and is cut to %d\n", tokens.size(), N_TEXT);
    }
    const int n_used = (int) std::min(tokens.size(), (size_t) N_TEXT);
    tokens.resize(N_TEXT, c.tok.encode("<|endoftext|>")[0]);

    // The transformer also sees the embeddings of the padding. Nothing attends to the padding, so it needs no keys and
    // values.
    std::vector<int32_t> positions(N_TEXT);
    std::vector<float>   mask_data((size_t) N_TEXT * n_used, -INFINITY);
    for (int i = 0; i < N_TEXT; i++) {
        positions[i] = i;
        std::fill_n(mask_data.begin() + (size_t) i * n_used, std::min(i + 1, n_used), 0.0f);
    }

    graph          g;
    ggml_context * ctx  = g.ctx;
    ggml_tensor *  pos  = g.input(GGML_TYPE_I32, positions.data(), N_TEXT);
    ggml_tensor *  mask = ggml_cast(ctx, g.input(GGML_TYPE_F32, mask_data.data(), n_used, N_TEXT), GGML_TYPE_F16);
    ggml_tensor *  x = ggml_get_rows(ctx, w.get("embed_tokens.weight"), g.input(GGML_TYPE_I32, tokens.data(), N_TEXT));
    ggml_tensor *  out = nullptr;

    // The hidden states are used directly as conditioning and are sensitive to rounding, so keep GPU backends from
    // working with 8-bit activations and 16-bit sums as they do by default
    auto lin = [&](const std::string & name, ggml_tensor * t) {
        t = linear(ctx, w, name, t);
        ggml_prec_set_acc(t, GGML_PREC_F32);
        ggml_prec_set_src(t, GGML_PREC_F16, 1);
        return t;
    };
    ggml_tensor * pos_used = ggml_view_1d(ctx, pos, n_used, 0);
    auto          rope     = [&](ggml_tensor * t, ggml_tensor * pos) {
        return ggml_rope_ext(ctx, t, pos, nullptr, c.te_head_dim, GGML_ROPE_TYPE_NEOX, 0, c.te_rope_theta, 1.0f, 0.0f,
                             1.0f, 0.0f, 0.0f);
    };

    for (int i = 0; i < c.te_layers; i++) {
        const std::string l = format("layers.%d.", i);

        ggml_tensor * h = rms_norm(ctx, w, l + "input_layernorm", x, c.te_norm_eps);
        ggml_tensor * q = lin(l + "self_attn.q_proj", h);
        ggml_tensor * u = ggml_view_2d(ctx, h, h->ne[0], n_used, h->nb[1], 0);
        ggml_tensor * k = lin(l + "self_attn.k_proj", u);
        ggml_tensor * v = lin(l + "self_attn.v_proj", u);
        q = ggml_reshape_3d(ctx, q, c.te_head_dim, c.te_heads, N_TEXT);
        k = ggml_reshape_3d(ctx, k, c.te_head_dim, c.te_kv_heads, n_used);
        v = ggml_reshape_3d(ctx, v, c.te_head_dim, c.te_kv_heads, n_used);
        q = rope(rms_norm(ctx, w, l + "self_attn.q_norm", q, c.te_norm_eps), pos);
        k = rope(rms_norm(ctx, w, l + "self_attn.k_norm", k, c.te_norm_eps), pos_used);
        x = ggml_add(ctx, x, lin(l + "self_attn.o_proj", attention(ctx, q, k, v, mask, c.params.flash_attn)));

        h = rms_norm(ctx, w, l + "post_attention_layernorm", x, c.te_norm_eps);
        h = ggml_swiglu_split(ctx, lin(l + "mlp.gate_proj", h), lin(l + "mlp.up_proj", h));
        x = ggml_add(ctx, x, lin(l + "mlp.down_proj", h));

        if (std::find(std::begin(TEXT_OUT), std::end(TEXT_OUT), i + 1) != std::end(TEXT_OUT)) {
            out = out ? ggml_concat(ctx, out, x, 0) : x;
        }
    }

    std::vector<float> result;
    g.prepare(c, out);
    g.compute(c, out, result);
    return result;
}

// ---------------------------------------------------------------------------------------------------------------------
// transformer

// Position of a token on the 4 axes, one array per axis
struct positions4 {
    std::vector<int32_t> axis[4];

    void add(int image, int row, int col, int text) {
        axis[0].push_back(image);
        axis[1].push_back(row);
        axis[2].push_back(col);
        axis[3].push_back(text);
    }
    void add_image(int image, int rows, int cols) {
        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < cols; x++) {
                add(image, y, x, 0);
            }
        }
    }
    int64_t size() const { return (int64_t) axis[0].size(); }
};

struct dit_builder {
    const flux2_context & c;
    const weights &       w;
    ggml_context *        ctx;
    ggml_tensor *         pos[4];

    ggml_tensor * lin(const std::string & name, ggml_tensor * x) { return linear(ctx, w, name, x); }

    // i-th of the modulation vectors that are concatenated in m
    ggml_tensor * chunk(ggml_tensor * m, int i) {
        const int64_t dim = (int64_t) c.dit_heads * c.dit_head_dim;
        return ggml_view_1d(ctx, m, dim, i * dim * ggml_element_size(m));
    }

    // norm(x) * (1 + scale) + shift
    ggml_tensor * modulate(ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) {
        x = ggml_norm(ctx, x, NORM_EPS);
        return ggml_add(ctx, ggml_add(ctx, x, ggml_mul(ctx, x, scale)), shift);
    }

    // rotates each quarter of the head dimension by the position on one axis
    ggml_tensor * rope(ggml_tensor * x) {
        ggml_tensor * out = nullptr;
        for (int a = 0; a < 4; a++) {
            ggml_tensor * part = ggml_view_3d(ctx, x, ROPE_AXIS_DIM, x->ne[1], x->ne[2], x->nb[1], x->nb[2],
                                              a * ROPE_AXIS_DIM * x->nb[0]);
            part = ggml_rope_ext(ctx, part, pos[a], nullptr, ROPE_AXIS_DIM, GGML_ROPE_TYPE_NORMAL, 0, c.dit_rope_theta,
                                 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            out  = out ? ggml_concat(ctx, out, part, 0) : part;
        }
        return out;
    }

    ggml_tensor * heads(ggml_tensor * x) { return ggml_reshape_3d(ctx, x, c.dit_head_dim, c.dit_heads, x->ne[1]); }

    ggml_tensor * feed_forward(const std::string & name, ggml_tensor * x) {
        return lin(name + ".linear_out", ggml_swiglu(ctx, lin(name + ".linear_in", x)));
    }

    // text and image have separate weights but attend to each other
    void double_block(int i, ggml_tensor *& txt, ggml_tensor *& img, ggml_tensor * mod_txt, ggml_tensor * mod_img) {
        const std::string b = format("transformer_blocks.%d.", i), a = b + "attn.";
        const int64_t     dim = txt->ne[0], n_txt = txt->ne[1], n_img = img->ne[1];

        ggml_tensor * ti = modulate(txt, chunk(mod_txt, 0), chunk(mod_txt, 1));
        ggml_tensor * ii = modulate(img, chunk(mod_img, 0), chunk(mod_img, 1));

        ggml_tensor * tq = rms_norm(ctx, w, a + "norm_added_q", heads(lin(a + "add_q_proj", ti)), NORM_EPS);
        ggml_tensor * tk = rms_norm(ctx, w, a + "norm_added_k", heads(lin(a + "add_k_proj", ti)), NORM_EPS);
        ggml_tensor * tv = heads(lin(a + "add_v_proj", ti));
        ggml_tensor * iq = rms_norm(ctx, w, a + "norm_q", heads(lin(a + "to_q", ii)), NORM_EPS);
        ggml_tensor * ik = rms_norm(ctx, w, a + "norm_k", heads(lin(a + "to_k", ii)), NORM_EPS);
        ggml_tensor * iv = heads(lin(a + "to_v", ii));

        ggml_tensor * x = attention(ctx, rope(ggml_concat(ctx, tq, iq, 2)), rope(ggml_concat(ctx, tk, ik, 2)),
                                    ggml_concat(ctx, tv, iv, 2), nullptr, c.params.flash_attn);
        ggml_tensor * tx = ggml_view_2d(ctx, x, dim, n_txt, x->nb[1], 0);
        ggml_tensor * ix = ggml_view_2d(ctx, x, dim, n_img, x->nb[1], n_txt * x->nb[1]);

        txt = ggml_add(ctx, txt, ggml_mul(ctx, lin(a + "to_add_out", tx), chunk(mod_txt, 2)));
        img = ggml_add(ctx, img, ggml_mul(ctx, lin(a + "to_out.0", ix), chunk(mod_img, 2)));

        ti  = feed_forward(b + "ff_context", modulate(txt, chunk(mod_txt, 3), chunk(mod_txt, 4)));
        ii  = feed_forward(b + "ff", modulate(img, chunk(mod_img, 3), chunk(mod_img, 4)));
        txt = ggml_add(ctx, txt, ggml_mul(ctx, ti, chunk(mod_txt, 5)));
        img = ggml_add(ctx, img, ggml_mul(ctx, ii, chunk(mod_img, 5)));
    }

    // attention and feed-forward run in parallel and share their projections
    ggml_tensor * single_block(int i, ggml_tensor * x, ggml_tensor * mod) {
        const std::string a   = format("single_transformer_blocks.%d.attn.", i);
        const int64_t     dim = x->ne[0], n = x->ne[1];

        ggml_tensor * h    = lin(a + "to_qkv_mlp_proj", modulate(x, chunk(mod, 0), chunk(mod, 1)));
        const size_t  es   = ggml_element_size(h);
        auto          part = [&](int k) {
            return ggml_view_3d(ctx, h, c.dit_head_dim, c.dit_heads, n, c.dit_head_dim * es, h->nb[1], k * dim * es);
        };
        ggml_tensor * q    = rope(rms_norm(ctx, w, a + "norm_q", part(0), NORM_EPS));
        ggml_tensor * k    = rope(rms_norm(ctx, w, a + "norm_k", part(1), NORM_EPS));
        ggml_tensor * attn = attention(ctx, q, k, part(2), nullptr, c.params.flash_attn);
        ggml_tensor * mlp  = ggml_swiglu(
            ctx, ggml_cont(ctx, ggml_view_2d(ctx, h, h->ne[0] - 3 * dim, n, h->nb[1], 3 * dim * es)));

        h = lin(a + "to_out", ggml_concat(ctx, attn, mlp, 0));
        return ggml_add(ctx, x, ggml_mul(ctx, h, chunk(mod, 2)));
    }

    // Returns the velocity of the first n_out image tokens
    ggml_tensor * build(ggml_tensor * img, ggml_tensor * txt, ggml_tensor * time, int64_t n_out) {
        const int64_t n_txt = txt->ne[1];

        ggml_tensor * temb = lin("time_guidance_embed.timestep_embedder.linear_1", time);
        temb = ggml_silu(ctx, lin("time_guidance_embed.timestep_embedder.linear_2", ggml_silu(ctx, temb)));

        // all blocks of a kind share their modulation
        ggml_tensor * mod_img    = lin("double_stream_modulation_img.linear", temb);
        ggml_tensor * mod_txt    = lin("double_stream_modulation_txt.linear", temb);
        ggml_tensor * mod_single = lin("single_stream_modulation.linear", temb);

        img = lin("x_embedder", img);
        txt = lin("context_embedder", txt);
        for (int i = 0; i < c.dit_double; i++) {
            double_block(i, txt, img, mod_txt, mod_img);
        }
        ggml_tensor * x = ggml_concat(ctx, txt, img, 1);
        for (int i = 0; i < c.dit_single; i++) {
            x = single_block(i, x, mod_single);
        }

        x = ggml_view_2d(ctx, x, x->ne[0], n_out, x->nb[1], n_txt * x->nb[1]);
        ggml_tensor * mod = lin("norm_out.linear", temb);
        return lin("proj_out", modulate(x, chunk(mod, 1), chunk(mod, 0)));
    }
};

// Same schedule as the reference: linear, shifted towards high noise depending on resolution
static std::vector<float> make_sigmas(int steps, int n_tokens) {
    double mu = 0.00016927 * n_tokens + 0.45666666;
    if (n_tokens <= 4300) {
        const double m_10 = 8.73809524e-05 * n_tokens + 1.89833333;
        const double a    = (mu - m_10) / 190.0;
        mu                = a * steps + (mu - 200.0 * a);
    }
    std::vector<float> sigmas;
    for (int i = 0; i < steps; i++) {
        const double s = 1.0 - (double) i / steps;
        sigmas.push_back((float) (exp(mu) / (exp(mu) + (1.0 / s - 1.0))));
    }
    sigmas.push_back(0.0f);
    return sigmas;
}

// Same numbers as torch.randn on the CPU. n must be a multiple of 16
static std::vector<float> torch_randn(size_t n, uint64_t seed) {
    std::mt19937       rng((uint32_t) seed);
    std::vector<float> x(n);
    for (float & v : x) {
        v = (float) (rng() & 0xFFFFFF) * (1.0f / 16777216.0f);
    }
    for (size_t i = 0; i + 16 <= n; i += 16) {
        for (size_t j = i; j < i + 8; j++) {
            const float radius = sqrtf(-2.0f * logf(1.0f - x[j]));
            const float theta  = 2.0f * 3.14159265358979323846f * x[j + 8];
            x[j]     = radius * cosf(theta);
            x[j + 8] = radius * sinf(theta);
        }
    }
    return x;
}

// Latents are stored as tokens: [LATENT_CHANNELS, n_tokens]
struct latents {
    int                rows = 0, cols = 0;
    std::vector<float> data;
};

static latents denoise(const flux2_context & c, const std::vector<float> & text, const std::vector<latents> & refs,
                       int rows, int cols, int steps, uint64_t seed) {
    const int n_out = rows * cols;

    positions4 ids;
    for (int i = 0; i < N_TEXT; i++) {
        ids.add(0, 0, 0, i);
    }
    ids.add_image(0, rows, cols);

    // noise is drawn as [channels][rows][cols]
    const std::vector<float> noise = torch_randn((size_t) n_out * LATENT_CHANNELS, seed);
    std::vector<float>       x((size_t) n_out * LATENT_CHANNELS);
    for (int i = 0; i < n_out; i++) {
        for (int ch = 0; ch < LATENT_CHANNELS; ch++) {
            x[(size_t) i * LATENT_CHANNELS + ch] = noise[(size_t) ch * n_out + i];
        }
    }
    // reference images follow the image being generated, told apart by the first position axis
    for (size_t r = 0; r < refs.size(); r++) {
        ids.add_image(10 * (int) (r + 1), refs[r].rows, refs[r].cols);
        x.insert(x.end(), refs[r].data.begin(), refs[r].data.end());
    }

    float time[TIME_DIM];

    graph       g;
    dit_builder b { c, c.dit, g.ctx, {} };
    for (int a = 0; a < 4; a++) {
        b.pos[a] = g.input(GGML_TYPE_I32, ids.axis[a].data(), ids.size());
    }
    ggml_tensor * img_in = g.input(GGML_TYPE_F32, x.data(), LATENT_CHANNELS, ids.size() - N_TEXT);
    ggml_tensor * txt_in = g.input(GGML_TYPE_F32, text.data(), (int64_t) text.size() / N_TEXT, N_TEXT);
    ggml_tensor * out    = b.build(img_in, txt_in, g.input(GGML_TYPE_F32, time, TIME_DIM), n_out);
    g.prepare(c, out);

    const std::vector<float> sigmas = make_sigmas(steps, n_out);
    std::vector<float>       velocity;
    for (int s = 0; s < steps; s++) {
        const int64_t t0 = ggml_time_us();
        for (int i = 0; i < TIME_DIM / 2; i++) {
            const float arg = sigmas[s] * 1000.0f * expf(-logf(10000.0f) * (float) i / (TIME_DIM / 2));
            time[i]                = cosf(arg);
            time[i + TIME_DIM / 2] = sinf(arg);
        }
        g.compute(c, out, velocity);
        for (size_t i = 0; i < velocity.size(); i++) {
            x[i] += (sigmas[s + 1] - sigmas[s]) * velocity[i];
        }
        c.log("  step %d/%d in %.2f s\n", s + 1, steps, (ggml_time_us() - t0) / 1e6);
    }

    x.resize((size_t) n_out * LATENT_CHANNELS);
    return { rows, cols, std::move(x) };
}

// ---------------------------------------------------------------------------------------------------------------------
// VAE. Feature maps are [width, height, channels]

// The convolution, im2col and group norm of the Metal backend are slow: a plain loop, tiny threadgroups and too few
// threads. macOS also stops the GPU if a single operation takes too long. So the VAE is built there from matrix
// multiplications of limited size and ggml_norm
#ifndef FLUX2_VAE_MATMUL
#ifdef __APPLE__
#define FLUX2_VAE_MATMUL 1
#else
#define FLUX2_VAE_MATMUL 0
#endif
#endif

struct vae_builder {
    const weights & w;
    ggml_context *  ctx;
    bool            flash;
    bool            align; // see conv()
    bool            matmul = FLUX2_VAE_MATMUL == 2 || (align && FLUX2_VAE_MATMUL); // 2: also on the CPU, for tests

    ggml_tensor * per_channel(ggml_tensor * t) { return ggml_reshape_3d(ctx, t, 1, 1, t->ne[0]); }

    // Output rows [begin, end) of a convolution as [channels, width, rows], for a padded x: [channels, width, height] and
    // k: [channels, kernel width, kernel height, output channels]
    ggml_tensor * conv_rows(ggml_tensor * k, ggml_tensor * x, int stride, int64_t begin, int64_t end, int64_t step) {
        if (end - begin > step) {
            const int64_t mid = begin + (end - begin + 2 * step - 1) / (2 * step) * step;
            return ggml_concat(ctx, conv_rows(k, x, stride, begin, mid, step), conv_rows(k, x, stride, mid, end, step), 2);
        }
        const int64_t n = k->ne[0] * k->ne[1], width = (x->ne[1] - k->ne[1]) / stride + 1;
        ggml_tensor * sum = nullptr;
        for (int64_t row = 0; row < k->ne[2]; row++) {
            // The channels of neighboring pixels follow each other in memory. So the input of each output pixel can be
            // read in place, as rows that overlap. ggml only lets views have such a shape if it is set afterwards
            ggml_tensor * in = ggml_view_1d(ctx, x, n, (begin * stride + row) * x->nb[2]);
            in->ne[1] = width;
            in->ne[2] = end - begin;
            in->nb[1] = stride * x->nb[1];
            in->nb[2] = stride * x->nb[2];
            in->nb[3] = in->nb[2] * in->ne[2];
            ggml_tensor * y = ggml_mul_mat(ctx, ggml_view_2d(ctx, k, n, k->ne[3], k->nb[3], row * k->nb[2]), in);
            ggml_prec_set_acc(y, GGML_PREC_F32);
            ggml_set_name(y, CONV_NAME);
            sum = sum ? ggml_add(ctx, sum, y) : y;
        }
        return sum;
    }

    ggml_tensor * conv(const std::string & name, ggml_tensor * x, int stride = 1, int pad = -1) {
        ggml_tensor * k = w.get(name + ".weight");
        const int     p = pad >= 0 ? pad : (int) k->ne[0] / 2;
        if (matmul) {
            const int64_t width = (x->ne[0] + 2 * p - k->ne[0]) / stride + 1, rows = (x->ne[1] + 2 * p - k->ne[1]) / stride + 1;
            // at most 50 billion multiplications at a time
            const int64_t step = std::max<int64_t>(1, 50000000000 / (width * k->ne[0] * k->ne[2] * k->ne[3]));
            if (p > 0) {
                x = ggml_pad_ext(ctx, x, p, p, p, p, 0, 0, 0, 0);
            }
            x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
            k = ggml_cont(ctx, ggml_permute(ctx, k, 1, 2, 0, 3));
            x = ggml_add(ctx, conv_rows(k, x, stride, 0, rows, step), w.get(name + ".bias"));
            return ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        }
        // The Vulkan backend computes blocks of up to 256 output pixels, and can be much slower if they do
        // not divide the image. Zeros on the right and at the bottom, where the convolution assumes zeros anyway, make
        // the size fit without changing the result. They are cut off again.
        const int64_t w0 = (x->ne[0] + 2 * p - k->ne[0]) / stride + 1, h0 = (x->ne[1] + 2 * p - k->ne[1]) / stride + 1;
        int64_t       w1 = w0, h1 = h0;
        if (align && w0 * h0 % 256 != 0) {
            w1 = GGML_PAD(w0, 16);
            h1 = GGML_PAD(h0, 16);
            for (int64_t i = w0; i < w0 + 32; i++) {
                for (int64_t j = h0; j < h0 + 32; j++) {
                    if (i * j % 256 == 0 && i * j < w1 * h1) {
                        w1 = i;
                        h1 = j;
                    }
                }
            }
            x = ggml_pad(ctx, x, (int) (w1 - w0) * stride, (int) (h1 - h0) * stride, 0, 0);
        }
        x = ggml_conv_2d_direct(ctx, k, x, stride, stride, p, p, 1, 1);
        if (w1 != w0 || h1 != h0) {
            x = ggml_cont(ctx, ggml_view_3d(ctx, x, w0, h0, x->ne[2], x->nb[1], x->nb[2], 0));
        }
        return ggml_add(ctx, x, per_channel(w.get(name + ".bias")));
    }

    ggml_tensor * norm(const std::string & name, ggml_tensor * x) {
        if (matmul) {
            ggml_tensor * groups = ggml_reshape_2d(ctx, x, ggml_nelements(x) / 32, 32);
            x = ggml_reshape_3d(ctx, ggml_norm(ctx, groups, NORM_EPS), x->ne[0], x->ne[1], x->ne[2]);
        } else {
            x = ggml_group_norm(ctx, x, 32, NORM_EPS);
        }
        x = ggml_mul(ctx, x, per_channel(w.get(name + ".weight")));
        return ggml_add(ctx, x, per_channel(w.get(name + ".bias")));
    }

    ggml_tensor * resnet(const std::string & name, ggml_tensor * x) {
        ggml_tensor * h = conv(name + ".conv1", ggml_silu(ctx, norm(name + ".norm1", x)));
        h               = conv(name + ".conv2", ggml_silu(ctx, norm(name + ".norm2", h)));
        if (w.has(name + ".conv_shortcut.weight")) {
            x = conv(name + ".conv_shortcut", x);
        }
        return ggml_add(ctx, x, h);
    }

    ggml_tensor * attn(const std::string & name, ggml_tensor * x) {
        const int64_t width = x->ne[0], height = x->ne[1], ch = x->ne[2], n = width * height;

        ggml_tensor * h = ggml_reshape_2d(ctx, norm(name + ".group_norm", x), n, ch);
        h               = ggml_cont(ctx, ggml_transpose(ctx, h));
        ggml_tensor * q = ggml_reshape_3d(ctx, linear(ctx, w, name + ".to_q", h), ch, 1, n);
        ggml_tensor * k = ggml_reshape_3d(ctx, linear(ctx, w, name + ".to_k", h), ch, 1, n);
        ggml_tensor * v = ggml_reshape_3d(ctx, linear(ctx, w, name + ".to_v", h), ch, 1, n);
        h               = linear(ctx, w, name + ".to_out.0", attention(ctx, q, k, v, nullptr, flash));
        h               = ggml_cont(ctx, ggml_transpose(ctx, h));
        return ggml_add(ctx, x, ggml_reshape_3d(ctx, h, width, height, ch));
    }

    ggml_tensor * mid(const std::string & name, ggml_tensor * x) {
        x = resnet(name + ".resnets.0", x);
        x = attn(name + ".attentions.0", x);
        return resnet(name + ".resnets.1", x);
    }

    // [w, h, 3] -> [w / 8, h / 8, 64], mean and log variance
    ggml_tensor * encode(ggml_tensor * x) {
        x = conv("encoder.conv_in", x);
        for (int i = 0; i < 4; i++) {
            const std::string b = format("encoder.down_blocks.%d.", i);
            for (int r = 0; r < 2; r++) {
                x = resnet(b + format("resnets.%d", r), x);
            }
            if (i < 3) {
                x = conv(b + "downsamplers.0.conv", ggml_pad(ctx, x, 1, 1, 0, 0), 2, 0);
            }
        }
        x = mid("encoder.mid_block", x);
        x = conv("encoder.conv_out", ggml_silu(ctx, norm("encoder.conv_norm_out", x)));
        return conv("quant_conv", x);
    }

    // [w / 8, h / 8, 32] -> [w, h, 3]
    ggml_tensor * decode(ggml_tensor * x) {
        x = conv("decoder.conv_in", conv("post_quant_conv", x));
        x = mid("decoder.mid_block", x);
        for (int i = 0; i < 4; i++) {
            const std::string b = format("decoder.up_blocks.%d.", i);
            for (int r = 0; r < 3; r++) {
                x = resnet(b + format("resnets.%d", r), x);
            }
            if (i < 3) {
                x = conv(b + "upsamplers.0.conv", ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST));
            }
        }
        return conv("decoder.conv_out", ggml_silu(ctx, norm("decoder.conv_norm_out", x)));
    }
};

// mean and standard deviation of each latent channel
static void latent_stats(const weights & vae, std::vector<float> & mean, std::vector<float> & std) {
    mean.resize(LATENT_CHANNELS);
    std.resize(LATENT_CHANNELS);
    ggml_backend_tensor_get(vae.get("bn.running_mean"), mean.data(), 0, LATENT_CHANNELS * sizeof(float));
    ggml_backend_tensor_get(vae.get("bn.running_var"), std.data(), 0, LATENT_CHANNELS * sizeof(float));
    for (float & v : std) {
        v = sqrtf(v + 1e-4f);
    }
}

// Calls fn(index in the token array, index in the [w * 2, h * 2, 32] feature map, latent channel)
static void for_each_latent(int rows, int cols, const std::function<void(size_t, size_t, int)> & fn) {
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < cols; x++) {
            for (int ch = 0; ch < LATENT_CHANNELS; ch++) {
                const int    dy = (ch / 2) % 2, dx = ch % 2;
                const size_t token = ((size_t) y * cols + x) * LATENT_CHANNELS + ch;
                const size_t map   = ((size_t) (ch / 4) * rows * 2 + y * 2 + dy) * cols * 2 + x * 2 + dx;
                fn(token, map, ch);
            }
        }
    }
}

static latents encode_image(const flux2_context & c, const image_u8 & img) {
    const size_t       n = (size_t) img.w * img.h;
    std::vector<float> pixels(n * 3);
    for (size_t i = 0; i < n * 3; i++) {
        pixels[i % 3 * n + i / 3] = img.rgb[i] / 127.5f - 1.0f;
    }

    graph              g;
    ggml_tensor *      in  = g.input(GGML_TYPE_F32, pixels.data(), img.w, img.h, 3);
    ggml_tensor *      out = vae_builder { c.vae, g.ctx, c.params.flash_attn, c.backends.size() > 1 }.encode(in);
    std::vector<float> moments;
    g.prepare(c, out);
    g.compute(c, out, moments);

    std::vector<float> mean, std;
    latent_stats(c.vae, mean, std);
    latents z { img.h / PATCH_PIXELS, img.w / PATCH_PIXELS, {} };
    z.data.resize(n / (PATCH_PIXELS * PATCH_PIXELS) * LATENT_CHANNELS);
    for_each_latent(z.rows, z.cols, [&](size_t token, size_t map, int ch) {
        z.data[token] = (moments[map] - mean[ch]) / std[ch]; // the first half of moments is the mean
    });
    return z;
}

static image_u8 decode_image(const flux2_context & c, const latents & z) {
    std::vector<float> mean, std, in(z.data.size());
    latent_stats(c.vae, mean, std);
    for_each_latent(z.rows, z.cols, [&](size_t token, size_t map, int ch) {
        in[map] = z.data[token] * std[ch] + mean[ch];
    });

    graph              g;
    ggml_tensor *      x   = g.input(GGML_TYPE_F32, in.data(), z.cols * 2, z.rows * 2, LATENT_CHANNELS / 4);
    ggml_tensor *      out = vae_builder { c.vae, g.ctx, c.params.flash_attn, c.backends.size() > 1 }.decode(x);
    std::vector<float> pixels;
    g.prepare(c, out);
    g.compute(c, out, pixels);

    image_u8 img;
    img.w = z.cols * PATCH_PIXELS;
    img.h = z.rows * PATCH_PIXELS;
    img.rgb.resize(pixels.size());
    const size_t n = pixels.size() / 3;
    for (size_t i = 0; i < pixels.size(); i++) {
        const float v = pixels[i % 3 * n + i / 3] * 0.5f + 0.5f;
        img.rgb[i]    = (uint8_t) lrintf(std::min(1.0f, std::max(0.0f, v)) * 255.0f);
    }
    return img;
}

// ---------------------------------------------------------------------------------------------------------------------
// API

// Debugging aid: with FLUX2_DUMP_DIR set, intermediate results are written there as raw float32
static void dump(const char * name, const std::vector<float> & data) {
    if (const char * dir = getenv("FLUX2_DUMP_DIR")) {
        std::ofstream(std::string(dir) + "/" + name + ".bin", std::ios::binary)
            .write((const char *) data.data(), (std::streamsize) (data.size() * sizeof(float)));
    }
}

static const char * GPU_LOST = "the graphics card stopped responding and was reset by the system";

// Logs the error and leaves the context in a usable state, or marks it as lost
static void handle_error(flux2_context & c, const std::exception & e) {
    const auto * se = dynamic_cast<const std::system_error *>(&e);
    // VK_ERROR_DEVICE_LOST
    if (se && se->code().value() == -4 && strcmp(se->code().category().name(), "vk::Result") == 0) {
        c.abandon_gpu();
        emit_log(c.params, std::string("flux2: error: ") + GPU_LOST + "\n");
        return;
    }
    emit_log(c.params, std::string("flux2: error: ") + e.what() + "\n");
    if (dynamic_cast<const gpu_error *>(&e)) {
        c.gpu_lost = true;
        return;
    }
    if (c.sched) {
        ggml_backend_sched_reset(c.sched.get());
        if (!c.params.keep_loaded) {
            c.unload_all();
        }
    }
}

static image_u8 generate(flux2_context & c, const flux2_params & p) {
    if (c.gpu_lost) {
        fail(GPU_LOST);
    }
    if (!p.prompt) {
        fail("no prompt");
    }
    if (p.steps < 1) {
        fail("steps must be at least 1");
    }
    std::vector<image_u8> images;
    for (int i = 0; i < p.n_ref_images; i++) {
        const flux2_image & r = p.ref_images[i];
        if (!r.data || r.width < 64 || r.height < 64 || std::max(r.width, r.height) > 8 * std::min(r.width, r.height)) {
            fail("reference images must be at least 64x64 pixels with an aspect ratio of at most 8:1");
        }
        images.push_back(image_prepare_reference(r));
    }
    const int width  = p.width > 0 ? p.width : images.empty() ? 1024 : images[0].w;
    const int height = p.height > 0 ? p.height : images.empty() ? 1024 : images[0].h;
    const int cols = width / PATCH_PIXELS, rows = height / PATCH_PIXELS;
    if (cols < 1 || rows < 1 || width > 8192 || height > 8192) {
        fail(format("unsupported image size %dx%d", width, height));
    }

    // Networks are only in memory while they are needed, unless keep_loaded is set
    double gpu_free = c.gpu_free();
    auto   done     = [&](weights & w) {
        gpu_free = std::min(gpu_free, c.gpu_free()); // the memory for the computation is still allocated
        ggml_backend_sched_reset(c.sched.get());
        if (!c.params.keep_loaded || w.transient) {
            w.unload();
        }
    };
    const int64_t start = ggml_time_us();
    int64_t       t0    = start;
    auto          lap   = [&](const char * what) {
        const int64_t now = ggml_time_us();
        c.log("%s: %.2f s\n", what, (now - t0) / 1e6);
        t0 = now;
    };

    c.load(c.te);
    const std::vector<float> text = encode_prompt(c, p.prompt);
    done(c.te);
    dump("text", text);
    lap("encode prompt");

    std::vector<latents> refs;
    if (!images.empty()) {
        c.load(c.vae);
        for (const image_u8 & img : images) {
            refs.push_back(encode_image(c, img));
        }
        done(c.vae);
        dump("ref0", refs[0].data);
        lap("encode images");
    }

    c.load(c.dit);
    const latents z = denoise(c, text, refs, rows, cols, p.steps, p.seed);
    done(c.dit);
    dump("latents", z.data);
    lap("denoise");

    c.load(c.vae);
    image_u8 result = decode_image(c, z);
    done(c.vae);
    lap("decode image");
    if (gpu_free >= 0) {
        c.log("graphics memory: %.1f GB free at the lowest\n", gpu_free / 1e9);
    }
    c.log("total: %.2f s\n", (ggml_time_us() - start) / 1e6);
    return result;
}

flux2_context_params flux2_context_default_params(void) {
    flux2_context_params p = {};
    p.use_gpu              = true;
    p.flash_attn           = true;
    return p;
}

flux2_params flux2_default_params(void) {
    flux2_params p = {};
    p.steps        = 4;
    return p;
}

flux2_context * flux2_init(const char * model_path, flux2_context_params params) {
    try {
        std::unique_ptr<flux2_context> c(new flux2_context());
        c->params     = params;
        c->path       = model_path;
        c->te.prefix  = "te.";
        c->dit.prefix = "dit.";
        c->vae.prefix = "vae.";
        ggml_time_init();

        ggml_context * meta = nullptr;
        c->gguf.reset(gguf_init_from_file(model_path, { /*no_alloc =*/ true, /*ctx =*/ &meta }));
        c->meta.reset(meta);
        if (!c->gguf) {
            fail(std::string("cannot read model ") + model_path);
        }
        const char * arch = gguf_get_val_str(c->gguf.get(), c->key("general.architecture", GGUF_TYPE_STRING));
        if (strcmp(arch, "flux2-klein") != 0) {
            fail(format("unsupported architecture '%s', convert the model with flux2-convert", arch));
        }
        c->te_layers      = c->u32("te.layers");
        c->te_heads       = c->u32("te.heads");
        c->te_kv_heads    = c->u32("te.kv_heads");
        c->te_head_dim    = c->u32("te.head_dim");
        c->te_rope_theta  = c->f32("te.rope_theta");
        c->te_norm_eps    = c->f32("te.norm_eps");
        c->dit_double     = c->u32("dit.double_blocks");
        c->dit_single     = c->u32("dit.single_blocks");
        c->dit_heads      = c->u32("dit.heads");
        c->dit_head_dim   = c->u32("dit.head_dim");
        c->dit_rope_theta = c->f32("dit.rope_theta");
        if (c->te_layers < TEXT_OUT[2] || c->dit_head_dim != 4 * ROPE_AXIS_DIM) {
            fail("unsupported model configuration");
        }

        const int64_t   added = c->key("tokenizer.added_tokens", GGUF_TYPE_ARRAY);
        const int32_t * ids   = (const int32_t *) gguf_get_arr_data(c->gguf.get(), added);
        c->tok.init(c->strings("tokenizer.tokens"), c->strings("tokenizer.merges"),
                    std::vector<int32_t>(ids, ids + gguf_get_arr_n(c->gguf.get(), added)));

#ifdef _WIN32
        // Windows resets a GPU that is busy with one submission for more than 2 seconds. By default ggml submits up to
        // 100 operations at once, which takes too long with the many tokens of a reference image
        for (const auto & v : { std::make_pair("GGML_VK_MAX_NODES_PER_SUBMIT", "4"),
                                std::make_pair("GGML_VK_SERIALIZE_SUBMISSIONS", "1") }) {
            if (params.use_gpu && !getenv(v.first)) {
                _putenv_s(v.first, v.second);
            }
        }
#endif
        ggml_backend_load_all();
        if (params.use_gpu) {
            ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (!dev) {
                dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
            }
            ggml_backend_t gpu = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
            if (gpu) {
                c->backends.emplace_back(gpu);
            }
        }
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!cpu) {
            fail("no CPU backend");
        }
        c->backends.emplace_back(cpu);

        const int n_threads =
            params.n_threads > 0 ? params.n_threads : std::max(1, (int) std::thread::hardware_concurrency());
        auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu)), "ggml_backend_set_n_threads");
        if (set_threads) {
            set_threads(cpu, n_threads);
        }

        std::vector<ggml_backend_t> list;
        for (const auto & b : c->backends) {
            list.push_back(b.get());
        }
        c->sched.reset(ggml_backend_sched_new(list.data(), nullptr, (int) list.size(), MAX_NODES, false, true));
#ifdef __APPLE__
        if (list.size() > 1) {
            ggml_backend_sched_set_eval_callback(c->sched.get(), split_after, nullptr);
        }
#endif
        const char * device = ggml_backend_dev_description(ggml_backend_get_device(list[0]));
        if (list.size() > 1) {
            c->log("using GPU: %s\n", device);
        } else {
            c->log("using CPU: %s, %d threads\n", device, n_threads);
        }
        return c.release();
    } catch (const std::exception & e) {
        emit_log(params, std::string("flux2: error: ") + e.what() + "\n");
        return nullptr;
    }
}

void flux2_free(flux2_context * ctx) { delete ctx; }

bool flux2_load(flux2_context * ctx) {
    try {
        if (ctx->gpu_lost) {
            fail(GPU_LOST);
        }
        ctx->load_all();
        ctx->params.keep_loaded = true;
        return true;
    } catch (const std::exception & e) {
        ctx->params.keep_loaded = false;
        handle_error(*ctx, e);
        return false;
    }
}

bool flux2_gpu_lost(const flux2_context * ctx) { return ctx->gpu_lost; }

void flux2_unload(flux2_context * ctx) {
    if (ctx->gpu_lost) {
        return;
    }
    ctx->unload_all();
    ctx->params.keep_loaded = false;
}

bool flux2_generate(flux2_context * ctx, const flux2_params * params, flux2_image * out) {
    *out = {};
    try {
        const image_u8 img = generate(*ctx, *params);
        out->data          = (uint8_t *) malloc(img.rgb.size());
        if (!out->data) {
            fail("out of memory");
        }
        memcpy(out->data, img.rgb.data(), img.rgb.size());
        out->width  = img.w;
        out->height = img.h;
        return true;
    } catch (const std::exception & e) {
        handle_error(*ctx, e);
        return false;
    }
}

void flux2_image_free(flux2_image * image) {
    free(image->data);
    *image = {};
}
