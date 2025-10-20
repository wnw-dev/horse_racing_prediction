import streamlit as st
import pandas as pd
import joblib
from src.ml.data_utils import load_csv, preprocess
from src.ml.infer import load_pipeline, load_model, predict


def main():
    st.title("Horse Racing Top3 Prediction")

    st.sidebar.header("Actions")
    action = st.sidebar.selectbox("Action", ["Inference", "Training Results"])

    if action == 'Inference':
        st.header("Single record inference")
        uploaded = st.file_uploader("Optional: upload CSV with feature columns for batch inference", type=['csv'])

        # For demo assume features list
        feature_cols = st.text_input('Feature columns (comma separated)', 'feat1,feat2,feat3')
        feature_cols = [c.strip() for c in feature_cols.split(',') if c.strip()]

        if uploaded is not None:
            df = pd.read_csv(uploaded)
            st.write('Batch predictions:')
            pipeline = load_pipeline('models/pipeline.joblib')
            if pipeline is not None:
                X = df[feature_cols]
                probs = pipeline.predict_proba(X)[:, 1]
                preds = (probs >= 0.5).astype(int)
            else:
                scaler = joblib.load('models/scaler.joblib')
                model = load_model('models/best_model.joblib')
                X = df[feature_cols]
                X_scaled = scaler.transform(X)
                probs = model.predict_proba(X_scaled)[:, 1]
                preds = (probs >= 0.5).astype(int)
            out = df.copy()
            out['prob_top3'] = probs
            out['pred_top3'] = preds
            st.dataframe(out)
        else:
            st.write('Enter values for a single record:')
            record = {}
            for c in feature_cols:
                record[c] = float(st.number_input(c, value=0.0))

            if st.button('Predict'):
                pipeline = load_pipeline('models/pipeline.joblib')
                if pipeline is not None:
                    proba, pred = predict(pipeline, None, None, feature_cols, record)
                else:
                    scaler = joblib.load('models/scaler.joblib')
                    model = load_model('models/best_model.joblib')
                    proba, pred = predict(None, model, scaler, feature_cols, record)
                st.write(f'Probability top3: {proba:.4f}')
                st.write(f'Predicted top3: {bool(pred)}')

    else:
        st.header('Training results')
        st.write('If a model has been trained, show best params and feature importances')
        try:
            res = joblib.load('models/train_results.joblib')
            st.write('Best params:')
            st.json(res['best_params'])
            st.write('Feature importances:')
            st.bar_chart(res['feature_importances'].head(20))
        except Exception as e:
            st.write('No training results found. Run training script first.')


if __name__ == '__main__':
    main()
