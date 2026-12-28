#!/usr/bin/env python3
"""Runs the original PyTorch modules in float32 and compares them with the intermediate results of flux2-cli.

  mkdir dump
  FLUX2_DUMP_DIR=dump flux2-cli -m MODEL.gguf -p "a cat" -W 256 -H 256 -s 42 -o out.png
  python tests/reference.py MODEL_DIR dump out.png -p "a cat" -W 256 -H 256 -s 42

Needs: pip install torch diffusers transformers accelerate
"""
import argparse
import gc

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from PIL import Image
from transformers import AutoTokenizer, Qwen3ForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("dump")
ap.add_argument("output", help="image written by flux2-cli")
ap.add_argument("-p", "--prompt", required=True)
ap.add_argument("-i", "--image", action="append", default=[])
ap.add_argument("-W", "--width", type=int, required=True)
ap.add_argument("-H", "--height", type=int, required=True)
ap.add_argument("-s", "--seed", type=int, required=True)
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--save", help="write the reference image here")
args = ap.parse_args()

torch.set_grad_enabled(False)
P = Flux2KleinPipeline

# Weights stay in bfloat16 to fit into memory, but all arithmetic is float32
torch.nn.Linear.forward = lambda m, x: F.linear(x.float(), m.weight.float(), None if m.bias is None else m.bias.float())
torch.nn.Embedding.forward = lambda m, x: F.embedding(x, m.weight).float()


def compare(name, ours, ref):
    ours, ref = ours.reshape(-1).astype(np.float64), ref.reshape(-1).astype(np.float64)
    assert ours.shape == ref.shape, (name, ours.shape, ref.shape)
    err = np.linalg.norm(ours - ref) / np.linalg.norm(ref)
    cos = ours @ ref / np.linalg.norm(ours) / np.linalg.norm(ref)
    print(f"{name:10s} relative error {err:.5f}  cosine {cos:.6f}", flush=True)


def load_dump(name):
    return np.fromfile(f"{args.dump}/{name}.bin", dtype=np.float32)


te = Qwen3ForCausalLM.from_pretrained(f"{args.model}/text_encoder", dtype=torch.bfloat16)
te.model.layers = te.model.layers[:28]
tok = AutoTokenizer.from_pretrained(f"{args.model}/tokenizer")
text = P._get_qwen3_prompt_embeds(te, tok, args.prompt, dtype=torch.float32)
del te
gc.collect()
compare("text", load_dump("text"), text.numpy())

vae = AutoencoderKLFlux2.from_pretrained(f"{args.model}/vae", torch_dtype=torch.float32)
mean = vae.bn.running_mean.view(1, -1, 1, 1)
std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
proc = Flux2ImageProcessor(vae_scale_factor=16)

refs = []
for path in args.image:
    img = Image.open(path).convert("RGB")
    if img.width * img.height > 1024 * 1024:
        img = proc._resize_to_target_area(img, 1024 * 1024)
    x = proc.preprocess(img, height=img.height // 16 * 16, width=img.width // 16 * 16, resize_mode="crop")
    refs.append((P._patchify_latents(vae.encode(x).latent_dist.mode()) - mean) / std)
if refs:
    compare("ref0", load_dump("ref0"), P._pack_latents(refs[0]).numpy())

dit = Flux2Transformer2DModel.from_pretrained(f"{args.model}/transformer", torch_dtype=torch.bfloat16)
h, w = args.height // 16, args.width // 16
z = torch.randn((1, 128, h, w), generator=torch.Generator("cpu").manual_seed(args.seed))
ids = P._prepare_latent_ids(z)
x = P._pack_latents(z)
n = x.shape[1]
if refs:
    ids = torch.cat([ids, P._prepare_image_ids(refs)], dim=1)
    ref_tokens = torch.cat([P._pack_latents(r) for r in refs], dim=1)

sched = FlowMatchEulerDiscreteScheduler.from_pretrained(f"{args.model}/scheduler")
sched.set_timesteps(sigmas=np.linspace(1.0, 1 / args.steps, args.steps), mu=compute_empirical_mu(n, args.steps))
for t in sched.timesteps:
    inp = torch.cat([x, ref_tokens], dim=1) if refs else x
    v = dit(hidden_states=inp, timestep=t.expand(1) / 1000, encoder_hidden_states=text,
            txt_ids=P._prepare_text_ids(text), img_ids=ids, return_dict=False)[0]
    x = sched.step(v[:, :n], t, x, return_dict=False)[0]
del dit
gc.collect()
compare("latents", load_dump("latents"), x.numpy())

z = x.permute(0, 2, 1).reshape(1, 128, h, w) * std + mean
img = proc.postprocess(vae.decode(P._unpatchify_latents(z)).sample, output_type="pil")[0]
if args.save:
    img.save(args.save)
a, b = np.asarray(img, np.float64), np.asarray(Image.open(args.output).convert("RGB"), np.float64)
print(f"image      PSNR {10 * np.log10(255**2 / max(np.mean((a - b) ** 2), 1e-9)):.1f} dB")
