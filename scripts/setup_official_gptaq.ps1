$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Destination = if ($args.Count -gt 0) { $args[0] } else { Join-Path $Root 'third_party/GPTAQ' }
$Pin = 'd6bd2e41e9abc8f22a76d6ea789c450b6c143ced'
$Url = 'https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ.git'

if (Test-Path (Join-Path $Destination '.git')) {
    throw "GPTAQ checkout already exists: $Destination. Remove it manually for a fresh clone."
}
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
git clone $Url $Destination
git -C $Destination checkout --detach $Pin
Write-Host "Official GPTAQ pinned at $(git -C $Destination rev-parse HEAD)"
Write-Warning 'The upstream repository did not declare a root license at integration time. This script clones rather than redistributes upstream source; review licensing before redistribution.'
