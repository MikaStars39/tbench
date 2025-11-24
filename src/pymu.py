import pymupdf
import sys
import os
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading

def process_single_pdf(pdf_file, input_path):
    """Process a single PDF file: extract pages as images and move PDF to its own folder"""
    try:
        # Create folder with same name as PDF
        folder_name = pdf_file.stem  # Get filename without extension
        output_dir = input_path / folder_name
        output_dir.mkdir(exist_ok=True)
        
        # Extract PDF pages as images
        doc = pymupdf.open(str(pdf_file))
        for page in doc:
            pix = page.get_pixmap(dpi=300)
            pix.save(str(output_dir / f"page-{page.number}.png"))
        doc.close()
        
        # Move PDF file to corresponding folder
        shutil.move(str(pdf_file), str(output_dir / pdf_file.name))
        
        print(f"Completed: {pdf_file.name} -> {folder_name}/")
        
    except Exception as e:
        print(f"Error processing {pdf_file.name}: {str(e)}")

def process_pdfs_in_directory(input_dir, max_workers=32):
    """Read all PDFs in a directory, create folders with same names, and move PDF images and files into them"""
    input_path = Path(input_dir)
    
    # Get all PDF files in the directory
    pdf_files = list(input_path.glob("*.pdf"))
    
    if not pdf_files:
        print("No PDF files found in the directory")
        return
    
    print(f"Found {len(pdf_files)} PDF files. Processing with {max_workers} threads...")
    
    # Process PDFs using thread pool
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all PDF processing tasks
        futures = [executor.submit(process_single_pdf, pdf_file, input_path) for pdf_file in pdf_files]
        
        # Wait for all tasks to complete
        for future in futures:
            future.result()
    
    print(f"All {len(pdf_files)} PDF files processed successfully!")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python pymu.py <directory_path>")
        sys.exit(1)
    
    directory = sys.argv[1]
    if not os.path.isdir(directory):
        print(f"Error: {directory} is not a valid directory")
        sys.exit(1)
    
    process_pdfs_in_directory(directory)
    # python pymu.py data/chemA/chem1