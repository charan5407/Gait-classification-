# Launch GaitScreen AI Platform
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "    Launching GaitScreen AI Platform               " -ForegroundColor Green
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "Opening web browser at http://localhost:8000 ..." -ForegroundColor Yellow

Start-Process "http://localhost:8000"

python app.py
