$ErrorActionPreference = 'Stop'

$directory = Join-Path $PSScriptRoot '../weights'
New-Item -Path $directory -ItemType Directory -Force | Out-Null
$models = @(
    @{
        Name = 'extended.pt'
        Url = 'https://huggingface.co/Piyu12/fruit-veg-yolo11m-detector/resolve/82c9865261175e778ba5641cf8560b5d10439ec6/best.pt'
        Hash = '499ccee2169731363de26146d9989942c27f3849f64509e0b5190cbd1c679c19'
    },
    @{
        Name = 'mobile_sam.pt'
        Url = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/mobile_sam.pt'
        Hash = '6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f'
    }
)

foreach ($model in $models) {
    $target = Join-Path $directory $model.Name
    if (Test-Path -LiteralPath $target) {
        if ((Get-FileHash -LiteralPath $target).Hash -ne $model.Hash) {
            throw "$($model.Name) already exists with a different SHA-256."
        }
        Write-Host "$($model.Name) SHA-256 OK"
        continue
    }

    $temporary = Join-Path $directory ([guid]::NewGuid().ToString() + '.download')
    try {
        curl.exe --fail --location --retry 2 --max-time 180 --output $temporary $model.Url
        if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $temporary).Hash -ne $model.Hash) {
            throw "Download or SHA-256 check failed for $($model.Name)."
        }
        Move-Item -LiteralPath $temporary -Destination $target
        Write-Host "$($model.Name) SHA-256 OK"
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
    }
}
