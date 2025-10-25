# PowerShell script to run Streamlit app
Write-Host "Starting Streamlit application..." -ForegroundColor Green
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Please wait while the app starts..." -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

& .\.venv\Scripts\Activate.ps1
python -m streamlit run demo\streamlit_app.py --server.port 8501 --server.headless true

Read-Host "Press Enter to exit"
