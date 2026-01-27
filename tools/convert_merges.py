import argparse

def convert_merges(txt_path, output_path):
    with open(txt_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Skip header if it exists (GPT-2 merges.txt has a version header)
    if lines[0].startswith("#version"):
        lines = lines[1:]
        
    with open(output_path, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line)
            
    print(f"Processed {len(lines)} merges to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()
    convert_merges(args.input, args.output)
