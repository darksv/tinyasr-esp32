# Writes the model (31.6 MB, about 4 minutes) to the board; run.ps1 writes the application.
param([string]$Port = 'COM13')
Set-Location "$PSScriptRoot\.."; New-Item -ItemType Directory -Force out | Out-Null
if ((Get-Item models\pl.bin).Length -gt 0x1E70000) { 'models\pl.bin does not fit its partition'; exit 1 }
. C:\esp\v6.1\esp-idf\export.ps1 *> out\export.log
python -m esptool --chip esp32s3 -p $Port -b 921600 write-flash 0x190000 models\pl.bin *> out\model_flash.log
"exit $LASTEXITCODE"
