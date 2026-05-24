import sys
import torch
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline

MODEL_ID = "runwayml/stable-diffusion-inpainting"
INPUT_PATH = "debug_input.png"
MASK_PATH = "debug_mask.png"
OUTPUT_PATH = "debug_output_result.png"

PROMPT = (
    "seamless, high quality, highly detailed scene, "
    "matching environment continuity, natural lighting, "
    "photorealistic, 8k resolution"
)
NEGATIVE_PROMPT = (
    "blurry, low quality, artifacts, seam, border, edge discontinuity, "
    "distorted, deformed, watermark, text, logo, out of frame, "
    "poorly drawn, bad anatomy, disfigured"
)

NUM_INFERENCE_STEPS = 30
GUIDANCE_SCALE = 7.5
SEED = 42

print("=" * 60)
print("STEP 2: Model Inference Pipeline")
print("=" * 60)

if torch.cuda.is_available():
    device = torch.device("cuda")
    dtype = torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[INFO] GPU detected: {gpu_name}")
    print(f"[INFO] VRAM: {gpu_mem:.1f} GB")
else:
    print("[WARN] CUDA is not available. Falling back to CPU with float32 precision.")
    device = torch.device("cpu")
    dtype = torch.float32

print(f"[INFO] Using device: {device}")
print(f"[INFO] Using dtype: {dtype}")

print(f"\n[INFO] Loading model: {MODEL_ID}")
print("[INFO] (First run will download ~4 GB of weights — this is normal)")

try:
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
    )
    pipe = pipe.to(device)
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    sys.exit(1)

try:
    pipe.enable_xformers_memory_efficient_attention()
    print("[INFO] xformers memory-efficient attention enabled")
except Exception:
    print("[WARN] xformers not available — using default attention (higher VRAM usage)")

print("[OK]   Pipeline loaded successfully")

print(f"\n[INFO] Loading input image: {INPUT_PATH}")
input_image = Image.open(INPUT_PATH).convert("RGB")
print(f"[INFO] Input size: {input_image.size}")

print(f"[INFO] Loading mask image: {MASK_PATH}")
mask_image = Image.open(MASK_PATH).convert("L")
print(f"[INFO] Mask size:  {mask_image.size}")

assert input_image.size == (512, 512), f"Expected 512x512 input, got {input_image.size}"
assert mask_image.size == (512, 512), f"Expected 512x512 mask, got {mask_image.size}"
print("[OK]   Images loaded and validated")

print(f"\n[INFO] Running inference...")
print(f"       Prompt:          \"{PROMPT[:60]}...\"")
print(f"       Negative prompt: \"{NEGATIVE_PROMPT[:60]}...\"")
print(f"       Steps:           {NUM_INFERENCE_STEPS}")
print(f"       Guidance scale:  {GUIDANCE_SCALE}")
print(f"       Seed:            {SEED}")

generator = torch.Generator(device=device).manual_seed(SEED)

try:
    if device.type == "cuda":
        context = torch.autocast("cuda")
    else:
        import contextlib
        context = contextlib.nullcontext()

    with context:
        result = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=input_image,
            mask_image=mask_image,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=generator,
        )
    output_image = result.images[0]
except torch.cuda.OutOfMemoryError:
    print("\n[ERROR] CUDA Out of Memory!")
    print("        Suggestions:")
    print("        - Close other GPU processes")
    print("        - Reduce NUM_INFERENCE_STEPS")
    print("        - Use pipe.enable_attention_slicing() for lower VRAM GPUs")
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"        VRAM allocated: {allocated:.2f} GB | reserved: {reserved:.2f} GB")
    sys.exit(1)
except Exception as e:
    print(f"\n[ERROR] Inference failed: {e}")
    sys.exit(1)

output_image.save(OUTPUT_PATH)
print(f"\n[OK]   Saved output: {OUTPUT_PATH}")

if device.type == "cuda":
    allocated = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"\n[INFO] VRAM summary:")
    print(f"       Allocated: {allocated:.2f} GB")
    print(f"       Reserved:  {reserved:.2f} GB")
    print(f"       Peak:      {peak:.2f} GB")

print("\n" + "-" * 60)
print("Inference complete. Inspect the output:")
print(f"  Input:  {INPUT_PATH}")
print(f"  Mask:   {MASK_PATH}")
print(f"  Output: {OUTPUT_PATH}")
print("-" * 60)
