#include "convert.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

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
        flux2_convert(argv[1], argv[2], type, n_threads, [](int done, int total, const char * name) {
            fprintf(stderr, "\r[%3d/%3d] %-60s", done, total, name);
        });
        fprintf(stderr, "\nwrote %s\n", argv[2]);
    } catch (const std::exception & e) {
        fprintf(stderr, "\nerror: %s\n", e.what());
        return 1;
    }
    return 0;
}
