import argparse
import os
import json
from huggingface_hub import hf_hub_download
import torch

def fetch_assets(model_id, revision, cache_dir):
    print(f"=== Fetching assets for {model_id} ({revision}) ===")
    
    # Ensure cache directory exists
    model_cache = os.path.join(cache_dir, model_id, revision)
    os.makedirs(model_cache, exist_ok=True)
    
    files_to_download = [
        "config.json",
        "pytorch_model.bin",
        "vocab.json",
        "merges.txt"
    ]
    
    downloaded_files = []
    for filename in files_to_download:
        print(f"Downloading {filename}...")
        try:
            path = hf_hub_download(
                repo_id=model_id,
                filename=filename,
                revision=revision,
                cache_dir=cache_dir,
                local_dir=model_cache,
                local_dir_use_symlinks=False
            )
            downloaded_files.append(path)
        except Exception as e:
            print(f"Warning: Could not download {filename}: {e}")
            
    # Create a simple .pth file from pytorch_model.bin if it exists
    bin_path = os.path.join(model_cache, "pytorch_model.bin")
    pth_path = os.path.join(model_cache, "model.pth")
    
    if os.path.exists(bin_path) and not os.path.exists(pth_path):
        print(f"Converting {bin_path} to {pth_path}...")
        state_dict = torch.load(bin_path, map_location="cpu")
        torch.save(state_dict, pth_path)
        downloaded_files.append(pth_path)
        
    print(f"=== Assets ready in {model_cache} ===")
    for f in downloaded_files:
        print(f"  - {f}")
    
    return model_cache

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="distilgpt2")
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument("--cache-dir", type=str, default=".cache/models")
    args = parser.parse_args()
    
    fetch_assets(args.model, args.revision, args.cache_dir)
