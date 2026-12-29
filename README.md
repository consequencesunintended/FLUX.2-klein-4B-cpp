# flux2.cpp

[FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) inference in C/C++, in the spirit of
llama.cpp and whisper.cpp. Built on [ggml](https://github.com/ggml-org/ggml), no Python needed.

- text to image, and image editing with one or more reference images
- one GGUF file with everything in it: text encoder, transformer, VAE and tokenizer
- 4 to 8-bit quantization: 1024x1024 images with less than 4 GB of memory
- CPU, plus the GPU backends of ggml (Metal, CUDA, Vulkan, ...)
- small C API: [`include/flux2.h`](include/flux2.h)

![example](docs/example.jpg)

*q4_K, 1024x1024, 4 steps: "A cozy bookshop window at night in the rain, neon sign that says "FLUX.2 CPP",
reflections on wet pavement, photo"*

## Windows app

A small program with a window: type a prompt, optionally add a photo to edit, press the button. Download it from the
[latest release](../../releases/latest):

- `flux2-app.exe` runs on any 64-bit PC with AVX2 (most since 2013)
- `flux2-app-vulkan.exe` uses the graphics card. Tried on an NVIDIA GTX 1080 Ti: about 11 s for a new 512x512 image
  with the model loaded

The window title says which version it is, and the text at the bottom says what is really used, for example
"Running on GPU: NVIDIA GeForce RTX 4070". The graphics card version falls back to the CPU if it finds no graphics card.

The app normally loads the model for each image and frees the memory afterwards. *Load model* keeps it in memory
instead, which saves the loading time for every further image but needs about 8 GB of memory. The
graphics card version keeps it in graphics memory, except for the text encoder (3.3 GB) if that would leave less than
4 GB free: it then stays in main memory and is copied for each image. *Unload model* frees it.

After each image the app shows how long loading, reading the prompt and the photo, each step and finishing took.

Put it in a folder of its own. On first use it downloads the model (16 GB, 24 GB of free disk space needed, 8 GB kept).
Results are saved to the `output` folder next to it. Windows may warn about an unknown publisher because the file is
not signed: *More info*, *Run anyway*.

## Mac app

The same program for Macs with Apple silicon (M1 or later) and macOS 13.3 or later: `flux2-app-mac.zip`, which
releases after v1.0.3 contain. It runs on the graphics chip with Metal. Tested on a virtual
Mac so far, not on a real one yet.

Unpack it and move the app to *Applications*. It is not signed by a registered developer, so macOS refuses to open it at
first: try to open it once, then press *Open Anyway* in *System Settings > Privacy & Security*.

On first use it downloads the model (16 GB, 24 GB of free disk space needed, 8 GB kept) to
`~/Library/Application Support/FLUX.2 klein`. Results are saved to `~/Pictures/FLUX.2 klein`. 16 GB of memory are
recommended. For less, make a smaller model with `flux2-convert` (see below) and pick it with *Choose model*.

## Build

```bash
git clone --recursive https://github.com/consequencesunintended/FLUX.2-klein-4B-cpp
cd FLUX.2-klein-4B-cpp
cmake -B build
cmake --build build -j --config Release
```

Metal is enabled by default on macOS. For other GPUs, add an option to the first `cmake` command:
`-DGGML_CUDA=ON` for NVIDIA, or `-DGGML_VULKAN=ON` for most others.

Tested so far: CPU (x86-64 Linux and Windows), and Vulkan on an NVIDIA GTX 1080 Ti and on a software driver, where only
`--no-flash-attn` works, and Metal on a virtual Mac. CUDA uses the same code through ggml but has not been tried yet.

## Get the model

Download the original weights (16 GB) and convert them. The download can be deleted afterwards.

```bash
./scripts/download-model.sh models/FLUX.2-klein-4B
./build/bin/flux2-convert models/FLUX.2-klein-4B models/flux2-klein-4b-q8_0.gguf q8_0
```

| type   | file    | notes                                    |
|--------|---------|------------------------------------------|
| `f16`  | 14.2 GB | same images as the original              |
| `q8_0` | 7.6 GB  | recommended                              |
| `q4_K` | 4.2 GB  | smallest, details differ more            |

`q6_K`, `q5_K` and `q4_0` are available too.

## Use

Create an image:

```bash
./build/bin/flux2-cli -m models/flux2-klein-4b-q8_0.gguf -p "a red fox in fresh snow, golden hour" -o fox.png
```

Edit an image:

```bash
./build/bin/flux2-cli -m models/flux2-klein-4b-q8_0.gguf -i fox.png -p "make the fox wear a blue scarf" -o scarf.png
```

Repeat `-i` to combine several reference images. The main options:

| option           | meaning                                                                   |
|------------------|---------------------------------------------------------------------------|
| `-W N`, `-H N`   | output size, default: size of the first input image, or 1024x1024         |
| `-s N`           | seed, default: random                                                     |
| `--steps N`      | denoising steps, default: 4, which is what the model was distilled for    |
| `-t N`           | CPU threads                                                               |
| `--cpu`          | do not use the GPU                                                        |
| `--no-flash-attn`| plain attention, needs more memory; try it if a GPU hangs or fails        |

Time grows quickly with the image size. On a CPU, start with `-W 512 -H 512`.

### Performance

Measured on 4 vCPUs of a 2.6 GHz Xeon with AVX-512, without a GPU:

| model  | size      | per step | total | peak memory |
|--------|-----------|----------|-------|-------------|
| `q4_K` | 256x256   | 13 s     | 69 s  | -           |
| `q4_K` | 1024x1024 | 114 s    | 550 s | 3.7 GB      |

The three networks are loaded one after the other, so memory use is set by the largest one plus its working memory.

## Accuracy

[`tests/reference.py`](tests/reference.py) runs the original PyTorch modules in float32 and compares every stage. With
the `f16` model, both text to image and editing give practically the same image (PSNR above 65 dB). The noise generator is the one of
PyTorch, so a seed gives the same image as diffusers with a CPU generator and float32 latents.

## Limitations

- one image per run
- prompts are cut at 512 tokens, and are expected in Unicode NFC form, which is what keyboards produce
- no LoRA, no prompt upsampling

## License

The code in this repository is released under the [Apache License 2.0](LICENSE), the license of the model it runs and
of [diffusers](https://github.com/huggingface/diffusers), whose behavior it reproduces. You may use, change and sell
it, as long as you keep the license and copyright notices and say what you changed.

| Part | License |
|---|---|
| this code | Apache 2.0 |
| [FLUX.2 \[klein\] 4B weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), downloaded separately | Apache 2.0 |
| [ggml](https://github.com/ggml-org/ggml) | MIT |
| [nlohmann/json](https://github.com/nlohmann/json) | MIT |
| [stb](https://github.com/nothings/stb) | MIT or public domain |

If you pass on the programs, include [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).

Apache 2.0 covers the 4B model only: the FLUX.2 [klein] 9B weights have a non-commercial license. FLUX is a trademark of
Black Forest Labs. This is an independent project, not made or endorsed by them.
