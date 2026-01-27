import argparse
from transformers import AutoTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--tokens", type=str, required=True)
    args = parser.parse_args()
    
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ids = [int(t) for t in args.tokens.split(",")]
    print(tokenizer.decode(ids))

if __name__ == "__main__":
    main()
