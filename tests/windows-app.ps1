# Operates the Windows app through its window, like a user would, and takes screenshots.
# Without -Full it only starts the app with a photo. With -Full it also downloads the model, creates an image and
# edits a photo.
param([string] $App, [string] $Shots, [switch] $Full)
$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName System.Drawing
Add-Type @'
using System; using System.Text; using System.Runtime.InteropServices;
public static class Win {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
    [DllImport("user32.dll")] public static extern IntPtr GetDlgItem(IntPtr h, int id);
    [DllImport("user32.dll")] public static extern bool PostMessageW(IntPtr h, uint m, IntPtr w, IntPtr l);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr SendMessageW(IntPtr h, uint m, IntPtr w, string l);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr SendMessageW(IntPtr h, uint m, IntPtr w, StringBuilder l);
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
    public static string Text(IntPtr h) { var s = new StringBuilder(1000); SendMessageW(h, 0x0D, (IntPtr) 1000, s); return s.ToString(); }
}
'@
$PROMPT = 101; $GENERATE = 106; $DOWNLOAD = 108; $STATUS = 109; $LOAD = 112

$App = (Resolve-Path $App).Path
New-Item -ItemType Directory -Force $Shots | Out-Null
$Shots = (Resolve-Path $Shots).Path

function Start-App([string] $Photo) {
    $script:proc = if ($Photo) { Start-Process $App "`"$Photo`"" -PassThru } else { Start-Process $App -PassThru }
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep 1
        $proc.Refresh()
        if ($proc.HasExited) { throw "the app ended with code $($proc.ExitCode)" }
        if ($proc.MainWindowHandle -ne 0) { $script:win = $proc.MainWindowHandle; Start-Sleep 2; return }
    }
    throw 'the app shows no window'
}
function Save-Shot([string] $Name) {
    $r = New-Object Win+RECT
    [Win]::GetWindowRect($win, [ref] $r) | Out-Null
    $bmp = New-Object Drawing.Bitmap ($r.R - $r.L), ($r.B - $r.T)
    $g = [Drawing.Graphics]::FromImage($bmp)
    $dc = $g.GetHdc()
    [Win]::PrintWindow($win, $dc, 2) | Out-Null
    $g.ReleaseHdc($dc)
    $bmp.Save("$Shots\$Name.png")
}
function Get-Status { [Win]::Text([Win]::GetDlgItem($win, $STATUS)) }
function Click([int] $Id) { [Win]::PostMessageW($win, 0x111, [IntPtr] $Id, [IntPtr]::Zero) | Out-Null }
function Set-Prompt([string] $Text) { [Win]::SendMessageW([Win]::GetDlgItem($win, $PROMPT), 0x0C, [IntPtr]::Zero, $Text) | Out-Null }
function Wait-Status([string] $Start, [int] $Minutes) {
    $end = (Get-Date).AddMinutes($Minutes); $last = ''; $shown = Get-Date 0
    while ((Get-Date) -lt $end) {
        Start-Sleep 1
        $proc.Refresh()
        if ($proc.HasExited) { throw "the app ended with code $($proc.ExitCode)" }
        $s = Get-Status
        if ($s -ne $last -and ((Get-Date) - $shown).TotalSeconds -gt 15 -or $s.StartsWith($Start)) {
            Write-Host "$(Get-Date -Format T)  $s  [$([int] ($proc.PeakWorkingSet64 / 1MB)) MB peak]"; $last = $s; $shown = Get-Date
        }
        if ($s.StartsWith('Error')) { Save-Shot 'error'; throw $s }
        if ($s.StartsWith($Start)) { return }
    }
    throw "timeout, last status: $s"
}

if (-not $Full) {
    Start-App (Resolve-Path "$PSScriptRoot/../docs/example.jpg").Path
    Write-Host "status: $(Get-Status)"
    Save-Shot 'start'
    Stop-Process $proc
    return
}

Get-PSDrive -PSProvider FileSystem | Format-Table Name, Free | Out-String | Write-Host
Start-App
Save-Shot '1-first-start'
Click $DOWNLOAD
Start-Sleep 20
Save-Shot '2-download'
Wait-Status 'The model is ready' 60
Set-Prompt 'A red fox sitting in fresh snow, golden hour, photo'
Click $GENERATE
Start-Sleep 20
Save-Shot '3-working'
Wait-Status 'Saved as' 40
Save-Shot '4-created'
Stop-Process $proc
Start-Sleep 2

# the result becomes the photo to edit. A name with non-ASCII letters has to work too
$photo = "$Shots\5-Füchse 狐.png"
Copy-Item (Get-ChildItem "$(Split-Path $App)\output\*.png" | Select-Object -Last 1).FullName $photo
Start-App $photo
Click $LOAD
Wait-Status 'The model is loaded' 5
Set-Prompt 'Make the fox wear a blue knitted scarf'
Click $GENERATE
Start-Sleep 5
Wait-Status 'Saved as' 40
Save-Shot '6-edited'
$proc.Refresh(); Write-Host "loaded:   $([int] ($proc.WorkingSet64 / 1MB)) MB"
Click $LOAD
Wait-Status 'The model is unloaded' 1
$proc.Refresh(); Write-Host "unloaded: $([int] ($proc.WorkingSet64 / 1MB)) MB"
Stop-Process $proc
