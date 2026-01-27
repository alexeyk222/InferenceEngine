import argparse
import struct
import torch
import os
import numpy as np

# LMOD Format Constants
MAGIC = b'LMOD'
VERSION = 1

# DType mapping
DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_INT8 = 2
DTYPE_INT32 = 3

def get_dtype_code(dtype):
    if dtype == torch.float32: return DTYPE_FP32
    if dtype == torch.float16: return DTYPE_FP16
    if dtype == torch.int8: return DTYPE_INT8
    if dtype == torch.int32: return DTYPE_INT32
    return DTYPE_FP32 # Default

def write_lmod(state_dict, output_path):
    # 1. Prepare Catalog
    tensors = []
    string_table = bytearray()
    shapes_blob = bytearray()
    
    data_offset_start = 0 # Will be calculated later
    
    # Sort keys for deterministic order
    keys = sorted(state_dict.keys())
    
    current_data_offset = 0
    
    for name in keys:
        tensor = state_dict[name]
        
        # Name
        name_off = len(string_table)
        string_table.extend(name.encode('utf-8'))
        string_table.append(0) # Null terminator
        
        # Shape
        shape = list(tensor.shape)
        ndim = len(shape)
        shape_off = len(shapes_blob)
        for dim in shape:
            shapes_blob.extend(struct.pack('<I', dim))
            
        # Data size
        # Assume FP32 for now or use tensor.dtype
        # Convert to numpy to get bytes
        # Ensure contiguous
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float() # Convert BF16 to FP32 as C++ might not support BF16 easily yet
            
        np_array = tensor.cpu().numpy()
        data_bytes = np_array.tobytes()
        data_size = len(data_bytes)
        
        # Alignment padding (64 bytes)
        padding = (64 - (current_data_offset % 64)) % 64
        current_data_offset += padding
        
        entry = {
            'name': name,
            'name_off': name_off,
            'dtype': get_dtype_code(tensor.dtype),
            'ndim': ndim,
            'shape_off': shape_off,
            'data_off': current_data_offset, # Relative to data section start
            'data_size': data_size,
            'data_bytes': data_bytes,
            'padding': padding
        }
        
        current_data_offset += data_size
        tensors.append(entry)
        
    # 2. Calculate Offsets
    # Header: 32 bytes
    header_size = 32
    
    # Catalog:
    # string_table_size (4) + string_table + num_tensors * entry_size (32) + shapes_blob
    
    entry_size = 32 # 4+2+1+1+4+8+8 = 28 -> aligned to 32?
    # Struct:
    # name_off: 4
    # dtype: 2
    # ndim: 1
    # reserved: 1
    # shape_off: 4
    # data_off: 8
    # data_size: 8
    # Total: 28 bytes. Packed=1 means 28 bytes.
    entry_struct_size = 28
    
    catalog_size = 4 + len(string_table) + len(tensors) * entry_struct_size + len(shapes_blob)
    
    data_section_offset = header_size + catalog_size
    
    # Align data section to 64 bytes
    data_section_padding = (64 - (data_section_offset % 64)) % 64
    data_section_offset += data_section_padding
    
    # 3. Write File
    with open(output_path, 'wb') as f:
        # Header
        f.write(MAGIC)
        f.write(struct.pack('<H', VERSION))
        f.write(struct.pack('<B', 0)) # Little endian
        f.write(struct.pack('<I', len(tensors)))
        f.write(struct.pack('<Q', header_size))
        f.write(struct.pack('<Q', data_section_offset))
        
        # Pad header to header_size
        current_pos = f.tell()
        if current_pos < header_size:
            f.write(b'\x00' * (header_size - current_pos))
            
        # Catalog
        f.write(struct.pack('<I', len(string_table)))
        f.write(string_table)
        
        for t in tensors:
            # Adjust data_off to be absolute
            abs_data_off = data_section_offset + t['data_off']
            
            f.write(struct.pack('<I', t['name_off']))
            f.write(struct.pack('<H', t['dtype']))
            f.write(struct.pack('<B', t['ndim']))
            f.write(struct.pack('<B', 0)) # Reserved
            f.write(struct.pack('<I', t['shape_off']))
            f.write(struct.pack('<Q', abs_data_off))
            f.write(struct.pack('<Q', t['data_size']))
            
        f.write(shapes_blob)
        
        # Padding before data section
        f.write(b'\x00' * data_section_padding)
        
        # Data
        for t in tensors:
            f.write(b'\x00' * t['padding'])
            f.write(t['data_bytes'])
            
    print(f"Converted {len(tensors)} tensors to {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Convert GPT-2 weights to LMOD format')
    parser.add_argument('--input', type=str, required=True, help='Path to PyTorch state_dict (pth/pt)')
    parser.add_argument('--output', type=str, required=True, help='Output LMOD file path')
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        return
        
    print(f"Loading {args.input}...")
    # Load state dict
    # Map location to cpu
    try:
        state_dict = torch.load(args.input, map_location='cpu')
    except Exception as e:
        print(f"Failed to load state dict: {e}")
        return
        
    write_lmod(state_dict, args.output)

if __name__ == '__main__':
    main()
