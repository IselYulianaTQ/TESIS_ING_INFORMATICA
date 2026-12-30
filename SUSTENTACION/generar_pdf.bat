@echo off
REM Doble clic para generar el PDF de la sustentacion.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0generar_pdf.ps1"
pause
