# Run NOTEARS
Write-Host "Starting NOTEARS..." -ForegroundColor Cyan
python run_notears_cicids.py

# Check if NOTEARS succeeded
if ($LASTEXITCODE -ne 0) {
    Write-Host "`n❌ NOTEARS FAILED!" -ForegroundColor Red
    Write-Host "Falsification skipped." -ForegroundColor Red
    exit 1
}

Write-Host "`n✅ NOTEARS completed successfully!" -ForegroundColor Green

# Run Falsification
Write-Host "`nStarting Falsification..." -ForegroundColor Cyan
python falsify\520project_falsify.py

# Check if Falsification succeeded
if ($LASTEXITCODE -ne 0) {
    Write-Host "`n❌ FALSIFICATION FAILED!" -ForegroundColor Red
    exit 1
}

Write-Host "`n✅ FALSIFICATION COMPLETE!" -ForegroundColor Green
Write-Host "Check results/ and falsify/ folders for output" -ForegroundColor Green