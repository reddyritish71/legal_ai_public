1. Docker setup
   ```bash
    brew install docker
    brew install docker-compose
    colima start
2. Clone the Repository:
    ```bash
   git clone https://github.com/CRitish1/legal_ai.git
   cd legal_ai
3. Start PostgreSQL with Docker:
    ```bash
   docker compose down # Stopping the docker
   docker compose down -v # removing the volumes if any so that it will have the new setup
   docker compose up -d # It will ingest the data to postgresql.
4. Create a Python virtual environment:
    ```bash
    python3 -m venv venv
    source venv/bin/activate   # macOS/Linux
5. Install dependencies:
   ```bash
   pip install -r requirements.txt
6. Start FastAPI MCP
    ```bash
    export DATABASE_URL="postgresql://legaluser:legalpass@localhost:5432/legal_case_management"
    python run_uvicorn.py
7. Open the app in browser:
    ```bash
   API Root: http://127.0.0.1:8000
8. Ingest PDFs for the case
   ```bash
   python scripts/ingestion.py --case_id 2024-PI-001 --docs_dir ./sample_docs/2024-PI-001
9. Generate the demand letter
    ```bash
   python scripts/gen_demand_letter.py --case_id 2024-PI-001

      
   
   
