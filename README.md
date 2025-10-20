# horse_racing_prediction
horse racing prediction

## Quickstart

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Train a model:

```bash
python train_cli.py --csv data/your_data.csv --features feat1,feat2,feat3 --target top3
```

3. Run the Streamlit app for inference and dashboard:

```bash
streamlit run app.py
```

4. Build the Docker image:

```bash
docker build -t horse-racing-prediction:latest .
```

5. Run tests locally:

```bash
pytest -q
```

## Deployment

This repo includes a Dockerfile for containerization. To deploy to Azure, push the image to Azure Container Registry and create an Azure Web App for Containers or Azure Container Instances. For CI, a GitHub Actions workflow runs tests on push.

