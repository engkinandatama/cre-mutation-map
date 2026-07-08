import argparse
import json
import pandas as pd
from src.models.baseline import KmerBaseline
from src.data.preprocess import MPRADataProcessor

def main(args):
    # 1. Load & Process data
    processor = MPRADataProcessor(args.input, subset=args.subset)
    train_df, val_df, test_df = processor.process()

    # 2. Train baseline
    model = KmerBaseline(k=args.k)
    model.fit(train_df['sequence'].tolist(), train_df['label'].values)

    # 3. Evaluate
    metrics = model.evaluate(test_df['sequence'].tolist(), test_df['label'].values)

    # 4. Save metrics
    with open(args.output, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--subset", type=int, default=1000)
    parser.add_argument("--k", type=int, default=6)
    args = parser.parse_args()
    main(args)
