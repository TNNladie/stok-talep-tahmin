.PHONY: install data baselines quantile analysis store-item validate test-stage run forecast app test lint demo all

install:
	pip install -r requirements.txt

data:
	python -m src.data.download
	python -m src.data.clean

baselines:
	python -m src.evaluate_baselines

validate:
	python -m src.train_model --stage validation

quantile:
	python -m src.models.quantile --stage validation
	python -m src.models.quantile --stage test
	python -m src.inventory.simulate

analysis:
	python -m src.analysis

store-item:
	python -m src.evaluate_store_item --stores 1 2 3

test-stage:
	python -m src.train_model --stage test

run:
	python -m src.pipeline

forecast:
	python -m src.pipeline --forecast

app:
	streamlit run app/streamlit_app.py

test:
	python -m pytest -q

lint:
	ruff check src app tests

demo:
	python -m src.pipeline --demo

all: run forecast test
