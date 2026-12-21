# Local HTTP server for MeshCore Security web configurator on Windows (no Python needed).
# Listens on 127.0.0.1 only (secure context for Web Serial API in Chrome/Edge).
param(
    [int]$Port = 8765,
    [ValidateSet("index.html", "base.html")]
    [string]$Page = "index.html",
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$prefix = "http://127.0.0.1:$Port/"
$openUrl = if ($Page -eq "index.html") { $prefix } else { "$prefix$Page" }

$mime = @{
    ".html" = "text/html; charset=utf-8"
    ".css"  = "text/css; charset=utf-8"
    ".js"   = "application/javascript; charset=utf-8"
    ".mjs"  = "application/javascript; charset=utf-8"
    ".json" = "application/json; charset=utf-8"
    ".bin"  = "application/octet-stream"
}

$csp = "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'"

$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add($prefix)
try {
    $listener.Start()
} catch {
    # If another instance of serve.ps1 is already listening on this port, just open the requested page.
    if (-not $NoOpen) {
        Start-Process $openUrl
    }
    Write-Host "Server is already running on $prefix - opened $openUrl"
    exit 0
}

Write-Host "Web configurator running:"
Write-Host "  Object: $prefix"
Write-Host "  Base:   ${prefix}base.html"
Write-Host "Open in Google Chrome or Microsoft Edge. Press Ctrl+C to stop."

if (-not $NoOpen) {
    Start-Process $openUrl
}

try {
    while ($listener.IsListening) {
        $ctx = $listener.GetContext()
        $req = $ctx.Request
        $res = $ctx.Response
        try {
            $rawPath = [System.Uri]::UnescapeDataString($req.Url.AbsolutePath)
            if ($rawPath -eq "/") { $rawPath = "/index.html" }

            $allowed = ($rawPath -in @("/index.html", "/base.html", "/styles.css")) -or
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
            if ($req.HttpMethod -ne "HEAD") {
                $res.OutputStream.Write($bytes, 0, $bytes.Length)
            }
            $res.Close()
        } catch {
            try { $res.StatusCode = 500; $res.Close() } catch {}
        }
    }
} finally {
    $listener.Stop()
    $listener.Close()
}
