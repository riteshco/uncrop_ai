"""
verify_pipeline.py — Step 1: Data Pipeline Verification
========================================================
Loads one image from the validation set, creates:
  1. debug_ground_truth.png  — 512x512 center-cropped (scaled up if needed)
  2. debug_input.png         — 256x256 center patch pasted on 512x512 gray canvas
  3. debug_mask.png          — 512x512 binary mask (black center, white border)
"""

importos
importsys
importglob
fromPILimportImage




VALIDATION_DIR=os.path.join(".","organized_dataset","validation")
TARGET_SIZE=512
CROP_SIZE=256
GRAY_VALUE=(127,127,127)
OUTPUT_DIR="."




print("="*60)
print("STEP 1: Data Pipeline Verification")
print("="*60)

patterns=["*.jpg","*.jpeg","*.png","*.bmp","*.webp"]
image_paths=[]
forpatinpatterns:
    image_paths.extend(glob.glob(os.path.join(VALIDATION_DIR,pat)))

image_paths.sort()

ifnotimage_paths:
    print(f"[ERROR] No images found in {VALIDATION_DIR}")
sys.exit(1)

print(f"[INFO] Found {len(image_paths)} images in {VALIDATION_DIR}")

image_path=image_paths[0]
print(f"[INFO] Loading: {image_path}")
img=Image.open(image_path).convert("RGB")




orig_w,orig_h=img.size
print(f"[INFO] Original dimensions: {orig_w} x {orig_h}")





short_side=min(orig_w,orig_h)
ifshort_side<TARGET_SIZE:
    scale=TARGET_SIZE/short_side
new_w=int(orig_w*scale)
new_h=int(orig_h*scale)
img=img.resize((new_w,new_h),Image.LANCZOS)
print(f"[INFO] Scaled up to {new_w} x {new_h} (short side was {short_side})")
else:
    new_w,new_h=orig_w,orig_h


left=(new_w-TARGET_SIZE)//2
top=(new_h-TARGET_SIZE)//2
right=left+TARGET_SIZE
bottom=top+TARGET_SIZE
ground_truth=img.crop((left,top,right,bottom))

gt_path=os.path.join(OUTPUT_DIR,"debug_ground_truth.png")
ground_truth.save(gt_path)
print(f"[OK]   Saved ground truth ({TARGET_SIZE}x{TARGET_SIZE}): {gt_path}")




offset=(TARGET_SIZE-CROP_SIZE)//2
inner_crop=ground_truth.crop((offset,offset,offset+CROP_SIZE,offset+CROP_SIZE))
print(f"[INFO] Extracted inner {CROP_SIZE}x{CROP_SIZE} center crop")




canvas=Image.new("RGB",(TARGET_SIZE,TARGET_SIZE),GRAY_VALUE)
canvas.paste(inner_crop,(offset,offset))

input_path=os.path.join(OUTPUT_DIR,"debug_input.png")
canvas.save(input_path)
print(f"[OK]   Saved input image ({TARGET_SIZE}x{TARGET_SIZE}): {input_path}")




mask=Image.new("L",(TARGET_SIZE,TARGET_SIZE),255)
black_region=Image.new("L",(CROP_SIZE,CROP_SIZE),0)
mask.paste(black_region,(offset,offset))

mask_path=os.path.join(OUTPUT_DIR,"debug_mask.png")
mask.save(mask_path)
print(f"[OK]   Saved mask ({TARGET_SIZE}x{TARGET_SIZE}): {mask_path}")




print()
print("-"*60)
print("Pipeline verification complete. Please inspect these files:")
print(f"  1. {gt_path}    — full 512x512 ground truth")
print(f"  2. {input_path}       — 256x256 center on gray canvas")
print(f"  3. {mask_path}       — binary mask (black=known, white=inpaint)")
print("-"*60)
