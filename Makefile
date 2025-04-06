run-stream:
	python scripts/stream_data.py

test:
	pytest tests/

explain:
	python tests/test_evaluate_explanations.py

evaluate:
	python scripts/evaluate_models.py

clean:
	find . -type d -name "__pycache__" -exec rm -r {} +
	rm -f logs/*.csv logs/*.log logs/explanations/*.json
