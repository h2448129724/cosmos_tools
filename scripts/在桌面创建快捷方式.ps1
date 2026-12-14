param(
    [switch]$Cabf
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$desktop = [Environment]::GetFolderPath('DesktopDirectory')
if (-not $desktop -or -not (Test-Path -LiteralPath $desktop -PathType Container)) {
    throw '找不到当前用户的桌面目录。'
}

if ($Cabf) {
    $shortcutName = 'Cosmos 工具箱 (cabf).lnk'
    $launcherScript = Join-Path $RepoRoot 'start-cosmos-cabf.bat'
    $targetPath = $launcherScript
    $arguments = ''
} else {
    # 保留原 PowerShell 脚本的默认入口，两个快捷方式可以共存。
    $shortcutName = 'Cosmos 工具箱.lnk'
    $launcherScript = Join-Path $RepoRoot '启动Cosmos工具箱.ps1'
    $targetPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    $arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$launcherScript`""
}

if (-not (Test-Path -LiteralPath $launcherScript -PathType Leaf)) {
    throw "找不到启动脚本，请先拉取完整仓库。缺少文件 $launcherScript"
}

$shortcutPath = Join-Path $desktop $shortcutName
$wsh = New-Object -ComObject WScript.Shell
$shortcut = $wsh.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $targetPath
$shortcut.Arguments = $arguments
$shortcut.WorkingDirectory = $RepoRoot
$shortcut.IconLocation = "$env:SystemRoot\System32\shell32.dll,220"
$shortcut.Description = 'Launch the Cosmos toolbox'
$shortcut.Save()

Write-Host "已创建或更新桌面快捷方式 $shortcutPath"
