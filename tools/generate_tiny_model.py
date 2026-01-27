import struct
import numpy as np
import os

def generate_tiny_model(output_path):
    # Model parameters
    n_layer = 1
    n_embd = 4
    vocab_size = 10
    n_ctx = 128
    
    # Define tensors
    tensors = {
        "transformer.wte.weight": np.eye(vocab_size, n_embd, dtype=np.float32),
        "transformer.wpe.weight": np.zeros((n_ctx, n_embd), dtype=np.float32),
        "transformer.h.0.ln_1.weight": np.ones(n_embd, dtype=np.float32),
        "transformer.h.0.ln_1.bias": np.zeros(n_embd, dtype=np.float32),
        "transformer.h.0.attn.c_attn.weight": np.eye(n_embd, 3 * n_embd, dtype=np.float32),
        "transformer.h.0.attn.c_attn.bias": np.zeros(3 * n_embd, dtype=np.float32),
        "transformer.h.0.attn.c_proj.weight": np.eye(n_embd, n_embd, dtype=np.float32),
        "transformer.h.0.attn.c_proj.bias": np.zeros(n_embd, dtype=np.float32),
        "transformer.h.0.ln_2.weight": np.ones(n_embd, dtype=np.float32),
        "transformer.h.0.ln_2.bias": np.zeros(n_embd, dtype=np.float32),
        "transformer.h.0.mlp.c_fc.weight": np.eye(n_embd, 4 * n_embd, dtype=np.float32),
        "transformer.h.0.mlp.c_fc.bias": np.zeros(4 * n_embd, dtype=np.float32),
        "transformer.h.0.mlp.c_proj.weight": np.eye(4 * n_embd, n_embd, dtype=np.float32),
        "transformer.h.0.mlp.c_proj.bias": np.zeros(n_embd, dtype=np.float32),
        "transformer.ln_f.weight": np.ones(n_embd, dtype=np.float32),
        "transformer.ln_f.bias": np.zeros(n_embd, dtype=np.float32),
    }

    # Prepare string table
    names = sorted(tensors.keys())
    string_table = b""
    name_offsets = {}
    for name in names:
        name_offsets[name] = len(string_table)
        string_table += name.encode('utf-8') + b'\0'
    
    string_table_size = len(string_table)
    
    # Prepare shapes blob
    shapes_blob = []
    shape_offsets = {}
    current_shape_off = 0
    for name in names:
        shape = tensors[name].shape
        shape_offsets[name] = current_shape_off
        shapes_blob.extend(shape)
        current_shape_off += len(shape) * 4 # 4 bytes per uint32
    
    shapes_blob_bytes = struct.pack(f'<{len(shapes_blob)}I', *shapes_blob)
    
    num_tensors = len(names)
    
    # Calculate offsets
    header_size = 27
    catalog_offset = header_size
    
    entry_size = 28
    catalog_size = 4 + string_table_size + num_tensors * entry_size + len(shapes_blob_bytes)
    data_offset = catalog_offset + catalog_size
    
    # Align data_offset to 64 bytes
    data_offset = (data_offset + 63) // 64 * 64
    
    # Prepare entries and data
    entries = []
    data_blobs = []
    current_data_off = data_offset
    
    for name in names:
        tensor = tensors[name]
        data = tensor.tobytes()
        data_size = len(data)
        
        entry = struct.pack('<IHBBIQQ', 
            name_offsets[name],
            0, # DType.FP32
            len(tensor.shape),
            0, # reserved
            shape_offsets[name],
            current_data_off,
            data_size
        )
        entries.append(entry)
        data_blobs.append(data)
        current_data_off += data_size
    
    # Write file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        # Header
        f.write(struct.pack('<4sHB IQQ', b'LMOD', 1, 0, num_tensors, catalog_offset, data_offset))
        
        # Catalog
        f.write(struct.pack('<I', string_table_size))
        f.write(string_table)
        for entry in entries:
            f.write(entry)
        f.write(shapes_blob_bytes)
        
        # Padding to data_offset
        current_pos = f.tell()
        if data_offset > current_pos:
            f.write(b'\0' * (data_offset - current_pos))
        
        # Data
        for blob in data_blobs:
            f.write(blob)

if __name__ == "__main__":
    import sys
    output = "tests/fixtures/tiny-model.lmod"
    if len(sys.argv) > 1:
        output = sys.argv[1]
    generate_tiny_model(output)
    print(f"Generated {output}")
