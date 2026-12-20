# Shared portable config resolver for the Mistral 5 Nano / NemoChonk audit
# PowerShell scripts.
# Resolution order: explicit CLI value > environment variable >
# scripts/config.local.json > optional default > actionable error.

$script:NemoChonkConfigDir = $PSScriptRoot

function Get-NemoChonkLocalConfig {
    param([string]$ConfigDir = $script:NemoChonkConfigDir)
    $path = Join-Path $ConfigDir 'config.local.json'
    if (-not (Test-Path $path)) { return $null }
    try {
        return Get-Content -Path $path -Raw -Encoding UTF8 | ConvertFrom-Json
    } catch {
        throw "Invalid JSON in $path : $($_.Exception.Message)"
    }
}

function Get-NemoChonkConfigValue {
    param($Config, [string]$Key)
    if ($null -eq $Config) { return $null }
    $prop = $Config.PSObject.Properties[$Key]
    if ($null -eq $prop) { return $null }
    return $prop.Value
}

function Resolve-NemoChonkConfigString {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [bool]$HasCli = $false,
        [string]$CliValue = '',
        [string]$EnvName = '',
        [string]$ConfigKey = '',
        [string]$FallbackKey = '',
        [string]$ExampleKey = '',
        [string]$DefaultValue = ''
    )
    if ($HasCli -and -not [string]::IsNullOrWhiteSpace($CliValue)) { return $CliValue }
    if ($EnvName) {
        $ev = [Environment]::GetEnvironmentVariable($EnvName)
        if (-not [string]::IsNullOrWhiteSpace($ev)) { return $ev }
    }
    $cfg = Get-NemoChonkLocalConfig
    $cv = Get-NemoChonkConfigValue -Config $cfg -Key $ConfigKey
    if ($null -ne $cv -and -not [string]::IsNullOrWhiteSpace([string]$cv)) { return [string]$cv }
    if ($FallbackKey) {
        $fv = Get-NemoChonkConfigValue -Config $cfg -Key $FallbackKey
        if ($null -ne $fv -and -not [string]::IsNullOrWhiteSpace([string]$fv)) {
            return (Split-Path -Parent ([string]$fv))
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($DefaultValue)) { return $DefaultValue }
    $key = if ($ExampleKey) { $ExampleKey } else { $ConfigKey }
    $how = "Copy scripts/config.example.json to scripts/config.local.json and set '$key'"
    if ($EnvName) { $how += ", or set environment variable $EnvName" }
    $how += ", or pass -$Name"
    $configPath = Join-Path $script:NemoChonkConfigDir 'config.local.json'
    throw "Missing $Name. $how (config path checked: $configPath)."
}
