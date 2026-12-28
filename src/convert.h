#pragma once

#include "ggml.h"

#include <functional>
#include <string>

// Converts a Hugging Face checkpoint directory into a GGUF file. Throws std::exception on failure.
// progress(done, total, tensor name) is called after each tensor.
void flux2_convert(const std::string & dir, const std::string & out_path, ggml_type type, int n_threads,
                   const std::function<void(int, int, const char *)> & progress);
