# Builds the firmware, writes the application to the board and prints what it says: run.ps1 [-Seconds 30] [-Until text]
param([int]$Seconds = 30, [string]$Until = 'memory: internal', [string]$Port = "COM13", [string]$Times = "OFF")
Set-Location "$PSScriptRoot\..\firmware"; New-Item -ItemType Directory -Force ..\out | Out-Null
. C:\esp\v6.1\esp-idf\export.ps1 *> ..\out\export.log
idf.py "-DENCODER_TIMES=$Times" build *> ..\out\fw_build.log
if ($LASTEXITCODE) { Select-String ..\out\fw_build.log -Pattern 'error|undefined' | Select-Object -First 15 | ForEach-Object { $_.Line }; exit 1 }
Set-Location build; python -m esptool --chip esp32s3 -p $Port -b 921600 write-flash '@flash_args' *> ..\..\out\flash.log; if ($LASTEXITCODE) { Get-Content ..\..\out\flash.log -Tail 5; exit 1 }
python -I ..\..\tools\listen.py $Port $Seconds $Until
