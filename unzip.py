import os
import zipfile
from pathlib import Path
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

def unzip_file(zip_path, extract_to=None, verbose=False, print_lock=None):
    """
    Unzip a single zip file to the specified directory.
    
    Args:
        zip_path (str): Path to the zip file
        extract_to (str): Directory to extract to (default: same directory as zip)
        verbose (bool): Print extraction details
        print_lock (Lock): Thread lock for synchronized printing
    """
    def safe_print(*args, **kwargs):
        """Thread-safe print function"""
        if print_lock:
            with print_lock:
                print(*args, **kwargs)
        else:
            print(*args, **kwargs)
    
    zip_path = Path(zip_path)
    
    if not zip_path.exists():
        safe_print(f"Error: Zip file not found: {zip_path}")
        return False, str(zip_path)
    
    if not zip_path.suffix.lower() == '.zip':
        safe_print(f"Error: Not a zip file: {zip_path}")
        return False, str(zip_path)
    
    # Default extract location is same directory as zip file
    if extract_to is None:
        extract_to = zip_path.parent / zip_path.stem
    else:
        extract_to = Path(extract_to)
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Create extraction directory if it doesn't exist
            extract_to.mkdir(parents=True, exist_ok=True)
            
            if verbose:
                safe_print(f"Extracting {zip_path.name} to {extract_to}")
                safe_print(f"  Archive contains {len(zip_ref.namelist())} files")
            
            # Extract all files
            zip_ref.extractall(extract_to)
            
            if verbose:
                safe_print(f"  ✓ Successfully extracted to: {extract_to.absolute()}")
            
        return True, str(zip_path)
        
    except zipfile.BadZipFile:
        safe_print(f"Error: Corrupted zip file: {zip_path}")
        return False, str(zip_path)
    except Exception as e:
        safe_print(f"Error extracting {zip_path}: {e}")
        return False, str(zip_path)

def find_zip_files(directory="."):
    """Find all .zip files in the specified directory."""
    directory = Path(directory)
    return list(directory.glob("*.zip"))

def main():
    parser = argparse.ArgumentParser(description="Efficiently unzip *.zip files with parallel processing")
    parser.add_argument("files", nargs="*", help="Specific zip files to extract (default: all *.zip in current directory)")
    parser.add_argument("-d", "--directory", default=".", help="Directory to search for zip files (default: current directory)")
    parser.add_argument("-o", "--output", help="Output directory for extraction (default: same directory as zip)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    parser.add_argument("-j", "--jobs", type=int, default=4, help="Number of parallel jobs (default: 4)")
    
    args = parser.parse_args()
    
    # Determine which zip files to process
    if args.files:
        # Process specific files provided as arguments
        zip_files = [Path(f) for f in args.files]
    else:
        # Find all zip files in the specified directory
        zip_files = find_zip_files(args.directory)
        
        if not zip_files:
            print(f"No zip files found in {Path(args.directory).absolute()}")
            return
    
    print(f"Found {len(zip_files)} zip file(s) to process")
    print(f"Using {args.jobs} parallel worker(s)")
    if args.verbose:
        print()
    
    # Process zip files in parallel
    print_lock = Lock()
    success_count = 0
    failed_files = []
    
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        # Submit all tasks
        future_to_zip = {
            executor.submit(unzip_file, zip_file, args.output, args.verbose, print_lock): zip_file 
            for zip_file in zip_files
        }
        
        # Process completed tasks
        for future in as_completed(future_to_zip):
            zip_file = future_to_zip[future]
            try:
                success, filepath = future.result()
                if success:
                    success_count += 1
                    if not args.verbose:
                        print(f"✓ {Path(filepath).name}")
                else:
                    failed_files.append(filepath)
            except Exception as e:
                print(f"Unexpected error processing {zip_file}: {e}")
                failed_files.append(str(zip_file))
    
    print()
    print(f"Completed: {success_count}/{len(zip_files)} files extracted successfully")
    
    if failed_files:
        print(f"\nFailed files ({len(failed_files)}):")
        for failed in failed_files:
            print(f"  - {failed}")

if __name__ == "__main__":
    main()
