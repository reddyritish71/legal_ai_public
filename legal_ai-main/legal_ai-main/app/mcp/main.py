# app/mcp/main.py
"""
Main FastAPI application for the Legal Case Management (MCP) server.
Provides API endpoints to fetch case details, documents, events, parties,
and financial summaries from the PostgreSQL database.
"""

from dotenv import load_dotenv
load_dotenv()

import os
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException
from sqlalchemy import create_engine, text

# ----------------------------
# Database Configuration
# ----------------------------
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://legaluser:legalpass@localhost:5432/legal_case_management"
)
engine = create_engine(DATABASE_URL, future=True)

# Initialize FastAPI app
app = FastAPI(title="MCP Server")


# ----------------------------
# Utility Functions
# ----------------------------
def fetch_all(query: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """
    Execute a SQL query and return the results as a list of dictionaries.

    Args:
        query (str): SQL query string with optional named parameters.
        params (dict, optional): Dictionary of query parameters. Defaults to None.

    Returns:
        List[Dict[str, Any]]: List of result rows as dictionaries. Empty list if no rows found.
    """
    with engine.connect() as conn:
        result = conn.execute(text(query), params or {})
        columns = result.keys()
        rows = result.fetchall()
    return [dict(zip(columns, row)) for row in rows] if rows else []


# ----------------------------
# API Endpoints
# ----------------------------
@app.get("/")
def read_root() -> Dict[str, str]:
    """
    Root endpoint to verify that the server is running.

    Returns:
        Dict[str, str]: Welcome message.
    """
    return {"message": "Welcome! 🎉"}


@app.get("/mcp/get_case_details/{case_id}")
def get_case_details(case_id: str) -> Dict[str, Any]:
    """
    Retrieve all details for a given case, including parties, documents, and events.

    Args:
        case_id (str): Unique identifier for the case.

    Returns:
        Dict[str, Any]: Dictionary containing case details, parties, documents, and events.

    Raises:
        HTTPException: 404 if the case does not exist.
    """
    # Fetch main case information
    case_list = fetch_all("SELECT * FROM cases WHERE case_id = :case_id", {"case_id": case_id})
    if not case_list:
        raise HTTPException(status_code=404, detail="Case not found")

    case = case_list[0]
    parties = fetch_all("SELECT * FROM parties WHERE case_id = :case_id", {"case_id": case_id})
    documents = fetch_all("SELECT * FROM documents WHERE case_id = :case_id", {"case_id": case_id})
    events = fetch_all(
        "SELECT * FROM case_events WHERE case_id = :case_id ORDER BY event_date",
        {"case_id": case_id}
    )

    return {"case": case, "parties": parties, "documents": documents, "events": events}


@app.get("/mcp/get_case_documents/{case_id}")
def get_case_documents(case_id: str, category: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieve documents for a given case, optionally filtered by category.

    Args:
        case_id (str): Unique identifier for the case.
        category (str, optional): Document category filter. Defaults to None.

    Returns:
        List[Dict[str, Any]]: List of documents matching the query.
    """
    if category:
        return fetch_all(
            "SELECT * FROM documents WHERE case_id = :case_id AND doc_category = :cat",
            {"case_id": case_id, "cat": category}
        )
    return fetch_all("SELECT * FROM documents WHERE case_id = :case_id", {"case_id": case_id})


@app.get("/mcp/get_case_timeline/{case_id}")
def get_case_timeline(case_id: str, event_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieve chronological events for a given case, optionally filtered by event type.

    Args:
        case_id (str): Unique identifier for the case.
        event_type (str, optional): Filter by specific event type. Defaults to None.

    Returns:
        List[Dict[str, Any]]: List of events ordered by event_date.
    """
    if event_type:
        return fetch_all(
            "SELECT * FROM case_events WHERE case_id = :case_id AND event_type = :ev ORDER BY event_date",
            {"case_id": case_id, "ev": event_type}
        )
    return fetch_all(
        "SELECT * FROM case_events WHERE case_id = :case_id ORDER BY event_date",
        {"case_id": case_id}
    )


@app.get("/mcp/get_financial_summary/{case_id}")
def get_financial_summary(case_id: str) -> Dict[str, Any]:
    """
    Retrieve the financial summary for a case including total amount and breakdown by event type.

    Args:
        case_id (str): Unique identifier for the case.

    Returns:
        Dict[str, Any]: Total amount and breakdown by event type.
    """
    # Calculate total amount across all events
    summary_list = fetch_all(
        "SELECT COALESCE(SUM(amount),0) as total_amount FROM case_events WHERE case_id = :case_id",
        {"case_id": case_id}
    )
    total_amount = float(summary_list[0]["total_amount"]) if summary_list else 0.0

    # Breakdown by event type
    breakdown_list = fetch_all(
        "SELECT event_type, SUM(amount) as sum_amount FROM case_events WHERE case_id = :case_id GROUP BY event_type",
        {"case_id": case_id}
    )

    # Ensure JSON-serializable floats
    for row in breakdown_list:
        row["sum_amount"] = float(row.get("sum_amount") or 0.0)

    return {"total": total_amount, "breakdown": breakdown_list}


@app.get("/mcp/get_party_details/{case_id}")
def get_party_details(case_id: str, party_type: str) -> List[Dict[str, Any]]:
    """
    Retrieve party details for a given case, filtered by party type.

    Args:
        case_id (str): Unique identifier for the case.
        party_type (str): Type of party (e.g., plaintiff, defendant).

    Returns:
        List[Dict[str, Any]]: List of parties matching the given type.
    """
    return fetch_all(
        "SELECT * FROM parties WHERE case_id = :case_id AND party_type = :pt",
        {"case_id": case_id, "pt": party_type}
    )
