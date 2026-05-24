import argparse
import os
import sys
from outpaint_pipeline import OutpaintPipeline

def main():
    parser = argparse.ArgumentParser(description="CLI Tool for Generative Image Outpainting")
    parser.add_argument("-i", "--input", required=True, help="Path to the input image file")
    parser.add_argument("-o", "--output", default="final_uncropped.png", help="Path to save the output")
    parser.add_argument("-s", "--size", type=int, default=512, help="Target canvas resolution (default: 512)")
    parser.add_argument("-p", "--prompt", default="seamless, high quality, highly detailed scene, matching environment continuity", help="Text prompt to guide the AI")
    parser.add_argument("-n", "--negative", default="blurry, cropped, ugly, disjointed boundaries, messy, frame, border, visible seam", help="Negative prompt")
    parser.add_argument("--steps", type=int, default=50, help="Inference steps. Higher = better quality but slower (default: 50)")
    
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Cannot find input image at '{args.input}'")
        sys.exit(1)

    print("=== Generative Outpainting Pipeline ===")
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print("=======================================")
    
    pipeline = OutpaintPipeline()
    
    print("\nPreparing canvas and masks...")
    init_image, mask_image = pipeline.prepare_images(args.input, args.size)
    
    final_image = pipeline.generate(
        init_image=init_image, 
        mask_image=mask_image, 
        prompt=args.prompt, 
        negative_prompt=args.negative, 
        steps=args.steps
    )
    
    final_image.save(args.output)
    print(f"\nSUCCESS! Image saved to {args.output}")

if __name__ == "__main__":
    main()