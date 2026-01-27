import json
import struct
import argparse
import os

def convert_vocab(json_path, output_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        vocab = json.load(f)
    
    # Sort by ID for consistency (optional)
    items = sorted(vocab.items(), key=lambda x: x[1])
    
    with open(output_path, 'wb') as f:
        # Number of entries
        f.write(struct.pack('<I', len(items)))
        
        for string, token_id in items:
            # Encode string to UTF-8
            encoded = string.encode('utf-8')
            # Length of string
            f.write(struct.pack('<I', len(encoded)))
            # String bytes
            f.write(encoded)
            # Token ID
            f.write(struct.pack('<I', token_id))
            
    print(f"Converted {len(items)} tokens to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()
    convert_vocab(args.input, args.output)
