# Genera Sustentacion_rancha_Celia_Quispe.pdf a partir de index.html
# usando Chrome (o Edge) en modo sin ventana, igual que el PDF original.
# Uso:  clic derecho > "Ejecutar con PowerShell"   o   .\generar_pdf.ps1

$ErrorActionPreference = "Stop"
$aqui   = Split-Path -Parent $MyInvocation.MyCommand.Path
$html   = Join-Path $aqui "index.html"
$salida = Join-Path $aqui "Sustentacion_rancha_Celia_Quispe.pdf"

$navegadores = @(
  "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
  "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
  "$env:LocalAppData\Google\Chrome\Application\chrome.exe",
  "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
  "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe"
)
$nav = $navegadores | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $nav) { throw "No se encontró Chrome ni Edge." }

$url = "file:///" + ($html -replace '\\', '/')
& $nav --headless=new --disable-gpu --no-pdf-header-footer --allow-file-access-from-files `
       "--print-to-pdf=$salida" $url | Out-Null
Start-Sleep -Milliseconds 500
if (Test-Path $salida) { Write-Host "PDF generado: $salida" } else { throw "No se generó el PDF." }
