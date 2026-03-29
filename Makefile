.PHONY: up-prod up-dev up-dev-debug

up-dev:
	docker compose up -d --build
	# python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

up-prod:
	docker compose --profile prod up -d --build