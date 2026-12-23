.PHONY: install test run api ui docker clean
install:   ; pip install -r requirements-dev.txt
test:      ; python -m pytest -q
run:       ; python -m promptly run          # writes outputs/ (ranking, figures, dashboard.html)
api:       ; uvicorn promptly.api:app --reload --port 8000
ui:        ; streamlit run app/streamlit_app.py
docker:    ; docker compose up --build
clean:     ; rm -rf outputs/* .pytest_cache
