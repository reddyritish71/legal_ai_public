# run_uvicorn.py
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.mcp.main:app", host="127.0.0.1", port=8000, reload=True)