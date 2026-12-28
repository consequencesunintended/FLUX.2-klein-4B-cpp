// Converts the Hugging Face checkpoint of FLUX.2 [klein] (diffusers layout) into a single GGUF file,
// optionally quantizing the text encoder and the transformer.

#include "ggml.h"
#include "gguf.h"
#include "json.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;

// hidden states of the text encoder that condition the transformer; later layers are never evaluated
static const int TEXT_LAYERS = 27;

struct source_tensor {
    std::string          file;
    uint64_t             offset; // absolute position in the file
    uint64_t             size;
    std::string          dtype;
    std::vector<int64_t> shape; // as in PyTorch, slowest dimension first
};

struct output_tensor {
    std::string   name;
    source_tensor src;
    ggml_type     type;
    ggml_tensor * tensor;
};

static json read_json(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    return json::parse(f);
}

static void read_safetensors(const std::string & path, const std::string & prefix, std::vector<output_tensor> & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    const uint64_t file_size = (uint64_t) f.tellg();
    f.seekg(0);
    uint8_t len_bytes[8] = {};
    f.read((char *) len_bytes, 8);
    uint64_t len = 0;
    for (int i = 7; i >= 0; i--) {
        len = (len << 8) | len_bytes[i];
    }
    if (!f || file_size < 8 || len > file_size - 8) {
        throw std::runtime_error(path + " is not a safetensors file");
    }
    std::string header(len, '\0');
    f.read(&header[0], (std::streamsize) len);

    const json meta = json::parse(header);
    for (const auto & item : meta.items()) {
        if (item.key() == "__metadata__") {
            continue;
        }
        const uint64_t begin = item.value()["data_offsets"][0];
        const uint64_t end   = item.value()["data_offsets"][1];
        if (end < begin || end > file_size - 8 - len) {
            throw std::runtime_error(path + " is truncated, download it again");
        }
        output_tensor t;
        t.name = prefix + item.key();
        t.src  = { path, 8 + len + begin, end - begin, item.value()["dtype"],
                   item.value()["shape"].get<std::vector<int64_t>>() };
        out.push_back(std::move(t));
    }
}

static bool starts_with(const std::string & s, const char * p) { return s.rfind(p, 0) == 0; }
static bool contains(const std::string & s, const char * p) { return s.find(p) != std::string::npos; }

static ggml_type choose_type(const output_tensor & t, ggml_type wanted) {
    if (t.src.shape.size() < 2) {
        return GGML_TYPE_F32; // norms and biases
    }
    if (starts_with(t.name, "vae.")) {
        return GGML_TYPE_F16;
    }
    const bool in_block = starts_with(t.name, "te.") || contains(t.name, "transformer_blocks.");
    if (!in_block) {
        // The few layers that condition all blocks: cheap to keep precise. The modulation layers run only
        // once per step on a single vector.
        const bool large = contains(t.name, "modulation") || contains(t.name, "context_embedder");
        wanted           = large && ggml_is_quantized(wanted) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    }
    if (t.src.shape.back() % ggml_blck_size(wanted) != 0) {
        return GGML_TYPE_F16;
    }
    return wanted;
}

static void parallel_rows(int64_t n_rows, int n_threads, const std::function<void(int64_t, int64_t)> & fn) {
    std::vector<std::thread> pool;
    const int64_t            chunk = (n_rows + n_threads - 1) / n_threads;
    for (int64_t begin = 0; begin < n_rows; begin += chunk) {
        pool.emplace_back(fn, begin, std::min(n_rows, begin + chunk));
    }
    for (auto & t : pool) {
        t.join();
    }
}

static std::vector<uint8_t> convert_tensor(const output_tensor & t, int n_threads) {
    const int64_t n       = ggml_nelements(t.tensor);
    const int64_t per_row = t.tensor->ne[0];
    const int64_t n_rows  = n / per_row;

    const size_t src_elem = t.src.dtype == "F32" ? 4 : t.src.dtype == "BF16" || t.src.dtype == "F16" ? 2 : 0;
    if (src_elem == 0 || t.src.size != (uint64_t) n * src_elem) {
        throw std::runtime_error(t.name + ": unsupported data type " + t.src.dtype);
    }

    std::vector<uint8_t> raw(t.src.size);
    std::ifstream        f(t.src.file, std::ios::binary);
    f.seekg((std::streamoff) t.src.offset);
    f.read((char *) raw.data(), (std::streamsize) raw.size());
    if (!f) {
        throw std::runtime_error("read error in " + t.src.file);
    }

    std::vector<uint8_t> out(ggml_nbytes(t.tensor));
    ggml_quantize_init(t.type);
    parallel_rows(n_rows, n_threads, [&](int64_t begin, int64_t end) {
        std::vector<float> row(per_row);
        for (int64_t r = begin; r < end; r++) {
            const uint8_t * src = raw.data() + r * per_row * src_elem;
            if (t.src.dtype == "F32") {
                memcpy(row.data(), src, per_row * 4);
            } else if (t.src.dtype == "BF16") {
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, row.data(), per_row);
            } else {
                ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, row.data(), per_row);
            }
            uint8_t * dst = out.data() + r * ggml_row_size(t.type, per_row);
            if (t.type == GGML_TYPE_F32) {
                memcpy(dst, row.data(), per_row * 4);
            } else {
                ggml_quantize_chunk(t.type, row.data(), dst, 0, 1, per_row, nullptr);
            }
        }
    });
    return out;
}

static void set_string_array(gguf_context * gguf, const char * key, const std::vector<std::string> & v) {
    std::vector<const char *> ptr;
    for (const auto & s : v) {
        ptr.push_back(s.c_str());
    }
    gguf_set_arr_str(gguf, key, ptr.data(), ptr.size());
}

static void add_tokenizer(gguf_context * gguf, const std::string & dir) {
    const json vocab = read_json(dir + "/vocab.json");
    const json added = read_json(dir + "/added_tokens.json");

    std::vector<std::string> tokens;
    std::vector<int32_t>     added_ids;
    auto                     put = [&](const std::string & s, size_t id) {
        if (id >= tokens.size()) {
            tokens.resize(id + 1);
        }
        tokens[id] = s;
    };
    for (const auto & it : vocab.items()) {
        put(it.key(), it.value());
    }
    for (const auto & it : added.items()) {
        put(it.key(), it.value());
        added_ids.push_back(it.value());
    }

    std::vector<std::string> merges;
    std::ifstream            f(dir + "/merges.txt", std::ios::binary);
    std::string              line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty() && !starts_with(line, "#version")) {
            merges.push_back(line);
        }
    }
    if (merges.empty()) {
        throw std::runtime_error("cannot read " + dir + "/merges.txt");
    }
    set_string_array(gguf, "tokenizer.tokens", tokens);
    set_string_array(gguf, "tokenizer.merges", merges);
    gguf_set_arr_data(gguf, "tokenizer.added_tokens", GGUF_TYPE_INT32, added_ids.data(), added_ids.size());
}

static void convert(const std::string & dir, const std::string & out_path, ggml_type type, int n_threads) {
    const json te  = read_json(dir + "/text_encoder/config.json");
    const json dit = read_json(dir + "/transformer/config.json");

    std::vector<output_tensor> all;
    const json                 index = read_json(dir + "/text_encoder/model.safetensors.index.json");
    std::vector<std::string>   shards;
    for (const auto & it : index["weight_map"].items()) {
        shards.push_back(it.value());
    }
    std::sort(shards.begin(), shards.end());
    shards.erase(std::unique(shards.begin(), shards.end()), shards.end());
    for (const auto & s : shards) {
        read_safetensors(dir + "/text_encoder/" + s, "te.", all);
    }
    read_safetensors(dir + "/transformer/diffusion_pytorch_model.safetensors", "dit.", all);
    read_safetensors(dir + "/vae/diffusion_pytorch_model.safetensors", "vae.", all);

    std::vector<output_tensor> tensors;
    for (auto & t : all) {
        if (starts_with(t.name, "te.")) {
            int layer = 0;
            if (!starts_with(t.name, "te.model.")) {
                continue; // lm_head
            }
            t.name = "te." + t.name.substr(strlen("te.model."));
            if (starts_with(t.name, "te.norm") ||
                (sscanf(t.name.c_str(), "te.layers.%d.", &layer) == 1 && layer >= TEXT_LAYERS)) {
                continue;
            }
        }
        if (t.name == "vae.bn.num_batches_tracked") {
            continue;
        }
        t.type = choose_type(t, type);
        tensors.push_back(std::move(t));
    }

    ggml_init_params ip   = { ggml_tensor_overhead() * (tensors.size() + 1), nullptr, true };
    ggml_context *   ctx  = ggml_init(ip);
    gguf_context *   gguf = gguf_init_empty();

    gguf_set_val_str(gguf, "general.architecture", "flux2-klein");
    gguf_set_val_str(gguf, "general.name", "FLUX.2 [klein]");
    gguf_set_val_u32(gguf, "te.layers", TEXT_LAYERS);
    gguf_set_val_u32(gguf, "te.heads", te["num_attention_heads"]);
    gguf_set_val_u32(gguf, "te.kv_heads", te["num_key_value_heads"]);
    gguf_set_val_u32(gguf, "te.head_dim", te["head_dim"]);
    gguf_set_val_f32(gguf, "te.rope_theta", te["rope_theta"]);
    gguf_set_val_f32(gguf, "te.norm_eps", te["rms_norm_eps"]);
    gguf_set_val_u32(gguf, "dit.double_blocks", dit["num_layers"]);
    gguf_set_val_u32(gguf, "dit.single_blocks", dit["num_single_layers"]);
    gguf_set_val_u32(gguf, "dit.heads", dit["num_attention_heads"]);
    gguf_set_val_u32(gguf, "dit.head_dim", dit["attention_head_dim"]);
    gguf_set_val_f32(gguf, "dit.rope_theta", dit["rope_theta"]);
    add_tokenizer(gguf, dir + "/tokenizer");

    for (auto & t : tensors) {
        int64_t   ne[4] = { 1, 1, 1, 1 };
        const int nd    = (int) t.src.shape.size();
        if (nd < 1 || nd > 4) {
            throw std::runtime_error(t.name + ": unexpected shape");
        }
        for (int i = 0; i < nd; i++) {
            ne[i] = t.src.shape[nd - 1 - i];
        }
        if (t.name.size() >= GGML_MAX_NAME) {
            throw std::runtime_error(t.name + ": name too long");
        }
        t.tensor = ggml_new_tensor(ctx, t.type, nd, ne);
        ggml_set_name(t.tensor, t.name.c_str());
        gguf_add_tensor(gguf, t.tensor);
    }

    // metadata first, then one tensor at a time to keep memory use low
    std::vector<uint8_t> meta(gguf_get_meta_size(gguf));
    gguf_get_meta_data(gguf, meta.data());
    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("cannot write " + out_path);
    }
    out.write((const char *) meta.data(), (std::streamsize) meta.size());

    size_t total = meta.size();
    for (size_t i = 0; i < tensors.size(); i++) {
        std::vector<uint8_t> data = convert_tensor(tensors[i], n_threads);
        data.resize(GGML_PAD(data.size(), gguf_get_alignment(gguf)));
        out.write((const char *) data.data(), (std::streamsize) data.size());
        total += data.size();
        fprintf(stderr, "\r[%3zu/%3zu] %-60s %-5s", i + 1, tensors.size(), tensors[i].name.c_str(),
                ggml_type_name(tensors[i].type));
    }
    out.close();
    if (!out) {
        throw std::runtime_error("write error, is the disk full?");
    }
    fprintf(stderr, "\nwrote %s (%.2f GB)\n", out_path.c_str(), total / 1e9);

    gguf_free(gguf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    static const ggml_type types[] = { GGML_TYPE_F16,  GGML_TYPE_Q8_0, GGML_TYPE_Q6_K,
                                       GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0 };
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL_DIR OUTPUT.gguf TYPE [THREADS]\n\ntypes:", argv[0]);
        for (ggml_type t : types) {
            fprintf(stderr, " %s", ggml_type_name(t));
        }
        fprintf(stderr, "\n");
        return 1;
    }
    ggml_type type = GGML_TYPE_COUNT;
    for (ggml_type t : types) {
        std::string a = argv[3], b = ggml_type_name(t);
        std::transform(a.begin(), a.end(), a.begin(), ::tolower);
        std::transform(b.begin(), b.end(), b.begin(), ::tolower);
        if (a == b) {
            type = t;
        }
    }
    if (type == GGML_TYPE_COUNT) {
        fprintf(stderr, "unknown type '%s'\n", argv[3]);
        return 1;
    }
    const int n_threads = std::max(1, argc > 4 ? atoi(argv[4]) : (int) std::thread::hardware_concurrency());
    try {
        convert(argv[1], argv[2], type, n_threads);
    } catch (const std::exception & e) {
        fprintf(stderr, "\nerror: %s\n", e.what());
        return 1;
    }
    return 0;
}
