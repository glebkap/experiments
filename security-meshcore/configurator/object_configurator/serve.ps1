# Local HTTP server for MeshCore Security Object configurator on Windows (no Python needed).
param(
    [int]$Port = 8765,
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$prefix = "http://127.0.0.1:$Port/"

$mime = @{
    ".html" = "text/html; charset=utf-8"
    ".css"  = "text/css; charset=utf-8"
    ".js"   = "application/javascript; charset=utf-8"
    ".mjs"  = "application/javascript; charset=utf-8"
    ".json" = "application/json; charset=utf-8"
    ".svg"  = "image/svg+xml; charset=utf-8"
    ".bin"  = "application/octet-stream"
}

$csp = "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'"

$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add($prefix)
try {
    $listener.Start()
} catch {
    if (-not $NoOpen) { Start-Process $prefix }
    Write-Host "Server is already running on $prefix"
    exit 0
}

Write-Host "Object configurator running: $prefix"
Write-Host "Open in Google Chrome or Microsoft Edge. Press Ctrl+C to stop."
if (-not $NoOpen) { Start-Process $prefix }

try {
    while ($listener.IsListening) {
        $ctx = $listener.GetContext()
        $req = $ctx.Request
        $res = $ctx.Response
        try {
            $rawPath = [System.Uri]::UnescapeDataString($req.Url.AbsolutePath)
            if ($rawPath -eq "/") { $rawPath = "/index.html" }

            $allowed = ($rawPath -in @("/index.html", "/styles.css", "/pinout.svg")) -or
                       ($rawPath.StartsWith("/js/") -or $rawPath.StartsWith("/vendor/") -or $rawPath.StartsWith("/firmware/"))
            if (-not $allowed -or $rawPath.Contains("..") -or $rawPath.Contains("/.")) {
                $res.StatusCode = 403
                $res.Close()
                continue
            }

            $rel = $rawPath.TrimStart("/").Replace("/", [System.IO.Path]::DirectorySeparatorChar)
            $full = [System.IO.Path]::GetFullPath((Join-Path $root $rel))
            if (-not $full.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase) -or -not (Test-Path -LiteralPath $full -PathType Leaf)) {
                $res.StatusCode = 404
                $res.Close()
                continue
            }

            $ext = [System.IO.Path]::GetExtension($full).ToLowerInvariant()
            $res.ContentType = if ($mime.ContainsKey($ext)) { $mime[$ext] } else { "application/octet-stream" }
            $res.AddHeader("Cache-Control", "no-store")
            $res.AddHeader("X-Content-Type-Options", "nosniff")
            $res.AddHeader("X-Frame-Options", "DENY")
            $res.AddHeader("Content-Security-Policy", $csp)

            $bytes = [System.IO.File]::ReadAllBytes($full)
            $res.ContentLength64 = $bytes.Length
            if ($req.HttpMethod -ne "HEAD") { $res.OutputStream.Write($bytes, 0, $bytes.Length) }
            $res.Close()
        } catch {
            try { $res.StatusCode = 500; $res.Close() } catch {}
        }
    }
} finally {
    $listener.Stop()
    $listener.Close()
}
