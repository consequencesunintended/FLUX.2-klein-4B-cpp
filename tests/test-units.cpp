// Tests that do not need the model
#include "../examples/common/app-common.h"
#include "image.h"
#include "tokenizer.h"

#include <cstdio>
#include <cstdlib>

static void check(bool ok, const char * what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) {
        exit(1);
    }
}

// Downloads a file of 1000 blocks from a pretend server that often fails, in several interrupted runs
static bool download_works() {
    const fs::path    dir = fs::temp_directory_path() / "flux2-test-download";
    std::vector<char> data(1000 * 100 - 37);
    for (size_t i = 0; i < data.size(); i++) {
        data[i] = (char) (i * 7919 >> 5);
    }
    fs::remove_all(dir);
    fs::create_directories(dir);
    file_download file(dir / "file", data.size());
    file.block_size = 100;
    file.retry_ms   = 1;
    std::ofstream(file.part, std::ios::binary).write(data.data(), 1234); // left by an older version of the app

    std::atomic<int> calls { 0 }, limit { 300 };
    auto             fetch = [&](const std::string &, const fs::path & out, const std::string & range, const std::atomic<bool> &) {
        const int     call  = calls++;
        size_t        first = 0, last = 0;
        std::ofstream f(out, std::ios::binary);
        if (sscanf(range.c_str(), "%zu-%zu", &first, &last) != 2) {
            throw std::runtime_error("no range");
        }
        if (call >= limit || call % 7 == 3) {
            f.write(data.data() + first, (std::streamsize) (last - first) / 2);
            throw std::runtime_error("connection lost");
        }
        f.write(data.data() + first, (std::streamsize) (last - first + 1) - (call % 11 == 5)); // sometimes too short
        f.close();
        std::this_thread::sleep_for(std::chrono::milliseconds(call % 5 == 0 ? 30 : 0)); // the file must not be used yet
    };
    int      interruptions = 0;
    uint64_t have          = 0;
    for (;;) {
        try {
            file.run("", fetch, [] {});
            break;
        } catch (const std::exception &) {
            if (file.have() < have || ++interruptions > 20) {
                return false;
            }
            have  = file.have();
            limit = calls + 300;
            // as if the app was closed while it appended a block
            const uint64_t i = size_of(file.part) / 100;
            if (size_of(file.block_path(i)) == 100) {
                std::ofstream(file.part, std::ios::binary | std::ios::app).write(data.data() + size_of(file.part), 41);
            }
        }
    }
    std::ifstream     in(file.target, std::ios::binary);
    std::vector<char> result { std::istreambuf_iterator<char>(in), {} };
    in.close();
    const auto files = std::distance(fs::directory_iterator(dir), fs::directory_iterator());
    fs::remove_all(dir);
    return result == data && files == 1 && interruptions >= 2;
}

int main() {
    using strings = std::vector<std::string>;

    check(tokenizer::split("Hello world") == strings { "Hello", " world" }, "words keep their leading space");
    check(tokenizer::split("it's 42!") == strings { "it", "'s", " ", "4", "2", "!" }, "contractions and digits");
    check(tokenizer::split("a   b") == strings { "a", "  ", " b" }, "the last space joins the next word");
    check(tokenizer::split("a  \n\n b  ") == strings { "a", "  \n\n", " b", "  " }, "newlines end a whitespace run");
    check(tokenizer::split("hi!!\n\nyo") == strings { "hi", "!!\n\n", "yo" }, "punctuation takes newlines");
    check(tokenizer::split("(caf\xC3\xA9)") == strings { "(caf\xC3\xA9", ")" }, "non-ASCII letters");

    tokenizer tok;
    tok.init({ "a", "b", "c", "ab", "abc", "<|x|>" }, { "a b", "ab c" }, { 5 });
    check(tok.encode("abcab<|x|>c") == std::vector<int32_t> { 4, 3, 5, 2 }, "merges and added tokens");

    image_u8 gray { 100, 80, std::vector<uint8_t>(100 * 80 * 3, 77) };
    image_u8 small = image_resize_lanczos(gray, 33, 21);
    bool     flat  = small.rgb.size() == 33 * 21 * 3;
    for (uint8_t v : small.rgb) {
        flat = flat && v == 77;
    }
    check(flat, "resizing keeps a constant image constant");

    std::vector<uint8_t> big(2000 * 1000 * 3, 1);
    image_u8             ref = image_prepare_reference({ 2000, 1000, big.data() });
    check(ref.w == 1440 && ref.h == 720, "references are limited to 1 megapixel and multiples of 16");
    check(download_works(), "downloads survive errors and interruptions");
    return 0;
}
