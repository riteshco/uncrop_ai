importtorch
fromdiffusersimportStableDiffusionInpaintPipeline
fromPILimportImage,ImageDraw
importsys

classOutpaintPipeline:
    def__init__(self,device="cuda"):
        self.device=device
print("Loading Stable Diffusion Engine...")
try:
            self.pipe=StableDiffusionInpaintPipeline.from_pretrained(
"runwayml/stable-diffusion-inpainting",
torch_dtype=torch.float16,
variant="fp16"
).to(self.device)

self.pipe.safety_checker=None
exceptExceptionase:
            print(f"Failed to load model: {e}")
sys.exit(1)

defprepare_images(self,image_path,target_size=512):
        """Loads an image, scales it, creates the canvas and the mask."""
orig_img=Image.open(image_path).convert("RGB")


w,h=orig_img.size
min_dim=min(w,h)
scale=target_size/float(min_dim)
new_w,new_h=int(w*scale),int(h*scale)
resized_img=orig_img.resize((new_w,new_h),Image.Resampling.LANCZOS)


left=(new_w-target_size)//2
top=(new_h-target_size)//2
ground_truth=resized_img.crop((left,top,left+target_size,top+target_size))


crop_size=target_size//2
start=(target_size-crop_size)//2
end=start+crop_size
known_center=ground_truth.crop((start,start,end,end))


input_canvas=Image.new("RGB",(target_size,target_size),color=(127,127,127))
input_canvas.paste(known_center,(start,start))


mask=Image.new("L",(target_size,target_size),color=255)
draw=ImageDraw.Draw(mask)
draw.rectangle([start,start,end-1,end-1],fill=0)

returninput_canvas,mask

defgenerate(self,init_image,mask_image,prompt,negative_prompt,steps=50,scale=7.5):
        """Runs the diffusion inference loop."""
print(f"Running inference ({steps} steps)...")
try:
            withtorch.inference_mode():
                result=self.pipe(
prompt=prompt,
negative_prompt=negative_prompt,
image=init_image,
mask_image=mask_image,
num_inference_steps=steps,
guidance_scale=scale
).images[0]
returnresult
excepttorch.cuda.OutOfMemoryError:
            print("Error: CUDA Out of Memory. Reduce target size or close other apps.")
sys.exit(1)
exceptExceptionase:
            print(f"Error during inference: {e}")
sys.exit(1)