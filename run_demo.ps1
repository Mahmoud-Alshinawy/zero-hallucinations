[CmdletBinding()]
param(
    [ValidateRange(0, 65535)]
    [int]$Port = 8000,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$server = $null

try {
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.env') -PathType Leaf)) {
        throw 'Missing .env in the repository root. Add it before running the live demo.'
    }

    Push-Location -LiteralPath (Join-Path $PSScriptRoot 'frontend')
    try {
        if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
            throw 'Frontend build failed because npm is unavailable. Install Node.js with npm and try again.'
        }
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) {
            throw 'Frontend build failed. See the npm output above. If dependencies are missing, run npm install in frontend first.'
        }
    } finally {
        Pop-Location
    }

    $localPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    if ($Python -eq 'python' -and (Test-Path -LiteralPath $localPython -PathType Leaf)) {
        $Python = $localPython
    }
    $pythonCommand = Get-Command -Name $Python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $pythonCommand) {
        throw 'Python was not found. Activate the project virtual environment or pass its Python executable with -Python.'
    }

    $logDirectory = Join-Path $PSScriptRoot 'logs'
    $null = New-Item -Path $logDirectory -ItemType Directory -Force
    $runId = [Guid]::NewGuid().ToString('N')
    $startupLog = Join-Path $logDirectory "demo-$runId.log"
    $errorLog = Join-Path $logDirectory "demo-$runId-errors.log"
    $launch = @{
        FilePath = $pythonCommand.Source
        ArgumentList = 'chat_server.py'
        WorkingDirectory = $PSScriptRoot
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = $startupLog
        RedirectStandardError = $errorLog
    }

    $previousPort = [Environment]::GetEnvironmentVariable('PORT', 'Process')
    try {
        [Environment]::SetEnvironmentVariable('PORT', [string]$Port, 'Process')
        $server = Start-Process @launch
    } finally {
        [Environment]::SetEnvironmentVariable('PORT', $previousPort, 'Process')
    }

    Write-Host 'Waiting for the admission search index to warm up...'
    $deadline = [DateTime]::UtcNow.AddMinutes(5)
    $url = $null
    while ([DateTime]::UtcNow -lt $deadline -and -not $server.HasExited) {
        if (-not $url) {
            $ready = Select-String -LiteralPath $startupLog -Pattern 'chat ready: http://localhost:(\d+)' | Select-Object -Last 1
            if ($ready) {
                $url = 'http://127.0.0.1:' + $ready.Matches[0].Groups[1].Value
            }
        }
        if ($url) {
            try {
                $health = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 3
            } catch {
                $health = $null
            }
            if ($health -and $health.ok -eq $true) {
                Start-Process $url
                Write-Host "Demo ready at $url (server PID $($server.Id))."
                exit 0
            }
        }
        Start-Sleep -Milliseconds 500
    }

    if ($server.HasExited) {
        throw "Chat server exited during startup. See $errorLog and $startupLog."
    }
    throw "Chat server did not become healthy within five minutes. See $errorLog and $startupLog."
} catch {
    if ($server -and -not $server.HasExited) {
        $server.Kill()
    }
    Write-Error -Message $_.Exception.Message -ErrorAction Continue
    exit 1
}
