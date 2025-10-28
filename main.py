import os
import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

# Load the model first
print("Loading pipeline...")
pipeline = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2509", torch_dtype=torch.bfloat16)
pipeline.to('cuda')
pipeline.set_progress_bar_config(disable=None)
print("Pipeline loaded and ready!")
print()

# Interactive CLI loop
while True:
    print("=" * 60)
    print("Enter image paths and prompt (or 'quit' to exit)")
    print("=" * 60)
    
    # Get image paths
    image_paths_input = input("Enter image path(s) separated by comma: ").strip()
    if image_paths_input.lower() == 'quit':
        break
    
    image_paths = [path.strip() for path in image_paths_input.split(',')]
    
    # Load images
    try:
        images = []
        for path in image_paths:
            if not os.path.exists(path):
                print(f"Error: Image not found at {path}")
                continue
            img = Image.open(path)
            # Convert to RGB if image has alpha channel or is in different mode
            if img.mode != 'RGB':
                img = img.convert('RGB')
            images.append(img)
        
        if not images:
            print("No valid images loaded. Please try again.")
            continue
            
        print(f"Loaded {len(images)} image(s)")
    except Exception as e:
        print(f"Error loading images: {e}")
        continue
    
    # Get prompt
    prompt = input("Enter prompt: ").strip()
    if not prompt:
        print("Prompt cannot be empty. Please try again.")
        continue
    
    # Optional parameters
    print("\nOptional parameters (press Enter for defaults):")
    try:
        true_cfg_scale = input("true_cfg_scale (default: 4.0): ").strip()
        true_cfg_scale = float(true_cfg_scale) if true_cfg_scale else 4.0
        
        num_inference_steps = input("num_inference_steps (default: 40): ").strip()
        num_inference_steps = int(num_inference_steps) if num_inference_steps else 40
        
        guidance_scale = input("guidance_scale (default: 1.0): ").strip()
        guidance_scale = float(guidance_scale) if guidance_scale else 1.0
        
        seed = input("random seed (default: 0): ").strip()
        seed = int(seed) if seed else 0
    except ValueError as e:
        print(f"Invalid parameter value: {e}. Using defaults.")
        true_cfg_scale = 4.0
        num_inference_steps = 40
        guidance_scale = 1.0
        seed = 0
    
    # Generate output
    print("\nGenerating image...")
    inputs = {
        "image": images,
        "prompt": prompt,
        "generator": torch.manual_seed(seed),
        "true_cfg_scale": true_cfg_scale,
        "negative_prompt": " ",
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "num_images_per_prompt": 1,
    }
    
    try:
        with torch.inference_mode():
            output = pipeline(**inputs)
            output_image = output.images[0]
            
            # Save output
            output_filename = input("\nOutput filename (default: output_image_edit_plus.png): ").strip()
            output_filename = output_filename if output_filename else "output_image_edit_plus.png"
            
            output_image.save(output_filename)
            print(f"✓ Image saved at: {os.path.abspath(output_filename)}")
    except Exception as e:
        print(f"Error generating image: {e}")
    
    print()

print("Exiting...")