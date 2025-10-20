import os
import argparse
import joblib
from src.ml.data_utils import load_csv, preprocess
from src.ml.train import train_model
from sklearn.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Path to CSV data')
    parser.add_argument('--target', default='top3', help='Target column name')
    parser.add_argument('--features', required=True, help='Comma separated feature columns')
    args = parser.parse_args()

    df = load_csv(args.csv)
    feature_cols = [c.strip() for c in args.features.split(',')]
    X, y, scaler = preprocess(df, feature_cols, args.target)

    os.makedirs('models', exist_ok=True)

    model, results = train_model(X, y)

    # Save a single sklearn Pipeline containing scaler + model for easier inference
    pipeline = Pipeline([('scaler', scaler), ('model', model)])
    joblib.dump(pipeline, 'models/pipeline.joblib')

    joblib.dump(results, 'models/train_results.joblib')
    print('Training complete. Pipeline and artifacts saved in models/')


if __name__ == '__main__':
    main()
