import os
import re
import shutil
from PIL import Image
from pathlib import Path
from vllm import LLM, SamplingParams
from typing import List, Tuple

from vllm.model_executor.models.deepseek_ocr import NGramPerReqLogitsProcessor

from tqdm import tqdm


def process_directories(base_dir: str, output_dir: str = None, max_folders: int = None):
    """
    Process multiple directories, performing OCR on images and organizing results.
    
    Args:
        base_dir: Base directory containing subdirectories with images
        output_dir: Directory to move processed folders to (None = keep in place)
        max_folders: Maximum number of folders to process (None = all folders)
    """
    # Get all subdirectories
    subdirs = [d for d in Path(base_dir).iterdir() if d.is_dir()]
    subdirs.sort()  # Sort for consistent processing order
    
    # Create output directory if specified
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_dir}")
    
    processed_count = 0
    
    for subdir in tqdm(subdirs):
        # Check if already processed (has raw and figure folders)
        raw_dir = subdir / "raw"
        figure_dir = subdir / "figure"
        
        if raw_dir.exists() and figure_dir.exists():
            print(f"Skipping {subdir.name} - already processed")
            continue
        
        # Check max folders limit
        if max_folders is not None and processed_count >= max_folders:
            print(f"Reached max folders limit ({max_folders})")
            break
        
        print(f"\nProcessing folder: {subdir.name}")
        process_single_folder(subdir)
        
        # Move processed folder to output directory if specified
        if output_dir:
            try:
                dest_path = output_path / subdir.name
                shutil.move(str(subdir), str(dest_path))
                print(f"Moved processed folder to {dest_path}")
            except Exception as e:
                print(f"Error moving folder {subdir.name}: {e}")
        
        processed_count += 1
    
    print(f"\nTotal folders processed: {processed_count}")


def process_single_folder(folder_path: Path):
    """
    Process a single folder: OCR images, extract figures, organize files.
    
    Args:
        folder_path: Path to the folder containing images
    """
    # Find all image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
    image_files = [f for f in folder_path.iterdir() 
                   if f.is_file() and f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No images found in {folder_path.name}")
        return
    
    image_files.sort()  # Sort for consistent processing order
    print(f"Found {len(image_files)} images")
    
    # Create model instance
    llm = LLM(
        model="deepseek-ai/DeepSeek-OCR",
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        logits_processors=[NGramPerReqLogitsProcessor]
    )
    
    # Prepare batch input for all images
    model_inputs = []
    prompt = "<image>\n<|grounding|>Convert the document to markdown."
    
    for img_path in image_files:
        try:
            image = Image.open(img_path).convert("RGB")
            model_inputs.append({
                "prompt": prompt,
                "multi_modal_data": {"image": image}
            })
        except Exception as e:
            print(f"Error loading {img_path.name}: {e}")
            continue
    
    if not model_inputs:
        print("No valid images to process")
        return
    
    # Generate OCR outputs
    sampling_param = SamplingParams(
        temperature=0.0,
        max_tokens=8192,
        extra_args=dict(
            ngram_size=30,
            window_size=90,
            whitelist_token_ids={128821, 128822},  # whitelist: <td>, </td>
        ),
        skip_special_tokens=False,
    )
    
    print("Running OCR...")
    model_outputs = llm.generate(model_inputs, sampling_param)
    
    # Create output directories
    raw_dir = folder_path / "raw"
    figure_dir = folder_path / "figure"
    raw_dir.mkdir(exist_ok=True)
    figure_dir.mkdir(exist_ok=True)
    
    # Process each image and its OCR result
    all_text = []
    
    for idx, (img_path, output) in enumerate(zip(image_files, model_outputs)):
        ocr_text = output.outputs[0].text
        all_text.append(f"# Page {idx}: {img_path.name}\n\n{ocr_text}\n\n")
        
        # Extract figures from this page
        extract_images_from_result(
            str(img_path), 
            ocr_text, 
            figure_dir, 
            page_idx=idx
        )
        
        # Move original image to raw folder
        try:
            shutil.move(str(img_path), str(raw_dir / img_path.name))
            print(f"Moved {img_path.name} to raw/")
        except Exception as e:
            print(f"Error moving {img_path.name}: {e}")
    
    # Save combined text
    text_file = folder_path / "text.txt"
    with open(text_file, "w", encoding="utf-8") as f:
        f.writelines(all_text)
    
    print(f"Saved combined text to {text_file.name}")


def extract_images_from_result(image_path: str, ocr_text: str, 
                               output_dir: Path, page_idx: int = 0):
    """
    Extract images from OCR result.
    
    Args:
        image_path: Path to the original image
        ocr_text: OCR result text
        output_dir: Directory to save extracted images
        page_idx: Page index for naming extracted images
    """
    # Load original image
    try:
        original_image = Image.open(image_path).convert("RGB")
        image_width, image_height = original_image.size
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return
    
    # Find image references
    pattern = r'<\|ref\|>image<\|/ref\|><\|det\|>(.*?)<\|/det\|>'
    matches = re.findall(pattern, ocr_text, re.DOTALL)
    
    extracted_count = 0
    
    for idx, coord_text in enumerate(matches):
        try:
            # Parse coordinates
            coordinates = eval(coord_text.strip())
            if coordinates and len(coordinates) > 0:
                coords = coordinates[0]  # Take first coordinate set
                if len(coords) >= 4:
                    x1, y1, x2, y2 = coords[:4]
                    
                    # Convert to pixel coordinates
                    x1 = int(x1 / 999 * image_width)
                    y1 = int(y1 / 999 * image_height)
                    x2 = int(x2 / 999 * image_width)
                    y2 = int(y2 / 999 * image_height)
                    
                    # Crop and save
                    if x2 > x1 and y2 > y1:
                        cropped = original_image.crop((x1, y1, x2, y2))
                        output_path = output_dir / f"page{page_idx}_fig{idx}.jpg"
                        cropped.save(output_path)
                        extracted_count += 1
        except Exception as e:
            continue
    
    if extracted_count > 0:
        print(f"  Extracted {extracted_count} figures from page {page_idx}")


def vllm_ocr():
    """Legacy function for single image OCR"""
    # Create model instance
    llm = LLM(
        model="deepseek-ai/DeepSeek-OCR",
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        logits_processors=[NGramPerReqLogitsProcessor]
    )

    # Prepare batched input with your image file
    image_1 = Image.open("data/extracted_images/page-0.png").convert("RGB")
    prompt = "<image>\n<|grounding|>Convert the document to markdown."

    model_input = [
        {
            "prompt": prompt,
            "multi_modal_data": {"image": image_1}
        },
    ]

    sampling_param = SamplingParams(
                temperature=0.0,
                max_tokens=8192,
                # ngram logit processor args
                extra_args=dict(
                    ngram_size=30,
                    window_size=90,
                    whitelist_token_ids={128821, 128822},  # whitelist: <td>, </td>
                ),
                skip_special_tokens=False,
            )
    # Generate output
    model_outputs = llm.generate(model_input, sampling_param)

    # Print output
    ocr_text = model_outputs[0].outputs[0].text
    # save the text to a file
    with open("data/ocr_text.txt", "w") as f:
        f.write(ocr_text)
    
    extract_images_from_result("data/extracted_images/page-0.png", ocr_text, 
                              Path("data/extracted_images"), page_idx=0)


if __name__ == "__main__":
    # Example usage:
    # Process up to 5 folders in the data directory
    base_directory = "data/chemA/chem1"
    output_directory = "data/chemA/ocr"  # Processed folders will be moved here
    max_folders_to_process = 500  # Set to None to process all folders
    
    process_directories(base_directory, output_dir=output_directory, max_folders=max_folders_to_process)
