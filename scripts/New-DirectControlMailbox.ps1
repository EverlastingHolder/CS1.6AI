# Loaded by Test-Capture.ps1. Files are private to this dedicated game launch.
function New-DirectControlMailbox([string]$GameDirectory, [string]$ProfileDirectory) {
    $prefix = 'm' + [guid]::NewGuid().ToString('N').Substring(0, 7)
    $boot = Join-Path $GameDirectory "${prefix}_boot.cfg"
    $mailboxDirectory = (New-Item -ItemType Directory -Path (Join-Path $ProfileDirectory $prefix)).FullName
    $inbox = Join-Path $mailboxDirectory "${prefix}_in.cfg"
    $link = Join-Path $GameDirectory $prefix
    $buttonNames = 'left','right','lookup','lookdown','forward','back','moveleft','moveright','jump','duck'
    $lines = [Collections.Generic.List[string]]::new()
    $lines.Add(('alias {0}n ""' -f $prefix))
    for ($i = 0; $i -lt $buttonNames.Count; $i++) {
        $button = $buttonNames[$i]
        $key = 22000 + $i
        $lines.Add(('alias {0}dd{1} "+{2} {3};alias {0}d{1} {0}n;alias {0}u{1} {0}uu{1}"' -f $prefix,$i,$button,$key))
        $lines.Add(('alias {0}uu{1} "-{2} {3};alias {0}d{1} {0}dd{1};alias {0}u{1} {0}n"' -f $prefix,$i,$button,$key))
        $lines.Add("alias ${prefix}d$i ${prefix}dd$i")
        $lines.Add("alias ${prefix}u$i ${prefix}n")
    }
    $release = (0..9 | ForEach-Object { "${prefix}u$_" }) -join ';'
    $lines.Add(('alias {0}r "{1}"' -f $prefix,$release))
    $lines.Add(('alias {0}aa "alias {0}a {0}n;alias {0}b {0}bb;alias {0}c {0}t0;{0}w"' -f $prefix))
    $lines.Add(('alias {0}bb "alias {0}b {0}n;alias {0}a {0}aa;alias {0}c {0}t0;{0}w"' -f $prefix))
    $lines.Add("alias ${prefix}a ${prefix}aa")
    $lines.Add("alias ${prefix}b ${prefix}n")
    $lines.Add("alias ${prefix}c ${prefix}n")
    for ($i = 0; $i -lt 15; $i++) {
        $lines.Add(('alias {0}t{1} "alias {0}c {0}t{2}"' -f $prefix,$i,($i+1)))
    }
    $lines.Add(('alias {0}t15 "{0}r;alias {0}c {0}n"' -f $prefix))

    # One wait per poll. The finite two-level chain also terminates if wait
    # doesn't yield in a particular engine build. The last action is release.
    $lines.Add(('alias {0}p "exec {0}/{0}_in.cfg;{0}c;wait"' -f $prefix))
    for ($i = 0; $i -lt 31; $i++) {
        $lines.Add(('alias {0}i{1} "{0}p;{0}i{2}"' -f $prefix,$i,($i+1)))
    }
    $lines.Add(('alias {0}i31 "{0}p;{0}o"' -f $prefix))
    for ($i = 0; $i -lt 255; $i++) {
        $lines.Add(('alias {0}o{1} "alias {0}o {0}o{2};{0}i0"' -f $prefix,$i,($i+1)))
    }
    $lines.Add(('alias {0}o255 "{0}r"' -f $prefix))
    $lines.Add("${prefix}o0")
    $owned = [Collections.Generic.List[string]]::new()
    $createdLink = $false
    try {
        $null = New-Item -ItemType Junction -Path $link -Target $mailboxDirectory
        $createdLink = $true
        foreach ($file in @(@{Path=$inbox; Text="// empty`n"}, @{Path=$boot; Text=(($lines -join "`n") + "`n")})) {
            $stream = [IO.File]::Open($file.Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
            $owned.Add($file.Path)
            try {
                $bytes = [Text.Encoding]::ASCII.GetBytes($file.Text)
                $stream.Write($bytes, 0, $bytes.Length)
            } finally {
                $stream.Dispose()
            }
        }
    } catch {
        foreach ($file in $owned) { Remove-Item -LiteralPath $file -ErrorAction SilentlyContinue }
        if ($createdLink) { Remove-Item -LiteralPath $link -ErrorAction SilentlyContinue }
        throw
    }
    return @{Boot=$boot; Inbox=$inbox; Owned=$owned; Link=$link}
}
