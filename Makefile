.PHONY: install train test api dashboard clean

PYTHON ?= python

install:
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(PYTHON) -m src.pipeline

test:
	$(PYTHON) -m pytest -v

api:
	$(PYTHON) -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	$(PYTHON) -m streamlit run src/dashboard/app.py --server.port 8501

clean:
	rm -rf data/processed/*.parquet artifacts/*.joblib artifacts/*.json reports/figures/*.png
