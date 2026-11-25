# tests/check-c.sh's commands for Windows without MSYS2, which has no make
# or sh: a build made elsewhere and copied over (Windows' own tar.exe, from
# Windows 10 1803, unpacks a tar of the tree). Run from anywhere with the
# programs built (make check-c's prerequisites: pktito-c, the Makefile's
# TESTS and examples/transcribe, whose transcript is the last check),
#
#   powershell -File tests\check-c.ps1 [-V2 v2.pkf] [-V3 v3.pkf] [-Diar d.pkf] [-Embed e.pkf] [-Model m.pkf]
#
# with -ExecutionPolicy RemoteSigned before -File where the policy is
# Restricted (Windows 10's and 11's default), which runs no script. -V2 and
# -V3 are the models test.wav's transcripts are held with, and -Diar the
# diarizer conv2.wav's speakers are, -Embed the speaker embedder whose
# numbers test.wav's are held to, models\'s by default, each skipped
# with a line when it is not there; -Model is the one kcheck and the other
# test.wav checks use, -V2 by default. A relative path is the tree's, as
# check-c.sh takes MODEL. The first failure ends the run.
#
# A program's output goes to a file through cmd's > and is compared by its
# hash: PowerShell's own > and | decode it in the console's code page and
# write it out again, and that file is not the program's bytes.
param([string]$V2 = 'models\parakeet-tdt-0.6b-v2.pkf',
      [string]$V3 = 'models\parakeet-tdt-0.6b-v3.pkf',
      [string]$Diar = 'models\nemotron-3-diarization.pkf',
      [string]$Embed = 'models\redimnet2-b2-vox2-lm.pkf',
      [string]$Model = $V2)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
$tiny = 'tests\data\tiny.pkf'
$tinydiar = 'tests\data\tiny-diar.pkf'
$tinyembed = 'tests\data\tiny-embed.pkf'

function run([string]$cmd) {
    $cmd
    cmd /c $cmd
    if ($LASTEXITCODE) { "FAIL ($LASTEXITCODE): $cmd"; exit 1 }
}
function same([string]$a, [string]$b) { (Get-FileHash $a).Hash -eq (Get-FileHash $b).Hash }

run 'tests\mathcheck.exe'
run "tests\kcheck.exe `"$Model`""
run 'tests\q8check.exe'
run "tests\pkfcheck.exe $tiny tests\pkfcheck.wav"
run "tests\pkfcheck.exe $tinydiar"
run "tests\pkfcheck.exe $tinyembed"
run 'tests\wavcheck.exe tests\wavcheck.tmp'
run "tests\pathcheck.exe $tiny"
run 'tests\capcheck.exe'
run 'tests\langcheck.exe'
run 'tests\editioncheck.exe tests\editions.tsv'
run 'tests\editioncheck.exe tests\editions-rules.tsv'
run 'tests\chunkcheck.exe'
run "tests\transcheck.exe `"$Model`" tests\data\test.wav"
run "tests\growcheck.exe `"$Model`" tests\data\test.wav"
run "tests\sentcheck.exe `"$Model`" tests\data\test.wav"
run "tests\voicecheck.exe"

cmd /c "pktito-c.exe -m $tiny --json tests\pkfcheck.wav > tests\pkfcheck.json"
$r = $LASTEXITCODE
foreach ($a in '--srt tests\pkfcheck.wav', 'tests\pkfcheck.wav tests\pkfcheck.wav', '--fast tests\pkfcheck.wav') {
    if (-not $r) { cmd /c "pktito-c.exe -m $tiny $a > NUL"; $r = $LASTEXITCODE }
}
if ($r) { 'pktito-c: FAIL on the tiny model'; exit 1 }
'pktito-c: the tiny model through the CLI, chunked, four ways'
$r = 0
foreach ($a in "-m $tiny -m $tinydiar --json tests\pkfcheck.wav", "-m $tiny -m $tinydiar tests\pkfcheck.wav tests\pkfcheck.wav",
               "-m $tiny -m $tinydiar --srt tests\pkfcheck.wav", "-m $tinydiar speakers --json tests\pkfcheck.wav",
               "-m $tinydiar probs tests\pkfcheck.wav") {
    if (-not $r) { cmd /c "pktito-c.exe $a > NUL"; $r = $LASTEXITCODE }
}
if ($r) { 'pktito-c: FAIL on the tiny models with --speakers'; exit 1 }
'pktito-c --speakers: the tiny models through the CLI, five ways'

# check-c.sh's recording with no samples: refused, and the file beside it
# heard (a name that is not UTF-8 is not a name Windows has)
$e = 'tests\empty.wav'
[IO.File]::WriteAllBytes("$PWD\$e", [byte[]](0x52,0x49,0x46,0x46,36,0,0,0,0x57,0x41,0x56,0x45,0x66,0x6D,0x74,0x20,16,0,0,0,1,0,1,0,
    0x80,0x3E,0,0,0,0x7D,0,0,2,0,16,0,0x64,0x61,0x74,0x61,0,0,0,0))
cmd /c "pktito-c.exe --json -m $tiny $e > tests\empty.out 2> NUL"
$ok = $LASTEXITCODE -eq 1 -and (Get-Item tests\empty.out).Length -eq 0
if ($ok) {
    cmd /c "pktito-c.exe -m $tiny $e tests\pkfcheck.wav > tests\empty.out 2> NUL"
    $ok = $LASTEXITCODE -eq 1 -and (Get-Item tests\empty.out).Length -gt 0
}
Remove-Item $e, tests\empty.out -ErrorAction SilentlyContinue
if (-not $ok) { 'pktito-c: FAIL on a recording with no samples'; exit 1 }
'pktito-c: a recording with no samples refused'

# check-c.sh's names past ASCII, made from their code points so that this
# file means the same in every code page: Windows PowerShell 5.1 reads a
# script without a byte order mark in the system's.
$e, $n, $ya = [char]0xE9, [char]0xF1, [char]0x44F
$d = "tests\pathcheck-t${e}st-$n-$ya"
New-Item -ItemType Directory -Force $d | Out-Null
Copy-Item $tiny "$d\tiny-$e.pkf"
# the WAV keeps its own name, which --json writes, in a folder named past ASCII
Copy-Item tests\pkfcheck.wav "$d\pkfcheck.wav"
cmd /c "pktito-c.exe -m `"$d\tiny-$e.pkf`" --json `"$d\pkfcheck.wav`" > tests\pathcheck.json"
$ok = (-not $LASTEXITCODE) -and (same tests\pathcheck.json tests\pkfcheck.json)
# and the model through the environment, which getenv gives in the ANSI
# code page, as main's argv
$was = $env:PKTITO_MODEL
$env:PKTITO_MODEL = "$d\tiny-$e.pkf"
cmd /c "pktito-c.exe --json `"$d\pkfcheck.wav`" > tests\pathcheck.json"
$ok = $ok -and (-not $LASTEXITCODE) -and (same tests\pathcheck.json tests\pkfcheck.json)
$env:PKTITO_MODEL = $was
Remove-Item -Recurse -Force $d, tests\pathcheck.json
if (-not $ok) { 'pktito-c: FAIL on a model and a WAV named past ASCII'; exit 1 }
'pktito-c: a model and a WAV named past ASCII, from its command line and $PKTITO_MODEL'
Remove-Item tests\pkfcheck.wav, tests\pkfcheck.json

# a voice's embedding: the tiny embedder's and B2's, ref's numbers on one
# thread and on every core
foreach ($t in '', '-t 1 ') {
    cmd /c "pktito-c.exe embed $t-m $tinyembed --at 10 --seconds 2 tests\data\test.wav > tests\e.out"
    if (-not (same tests\e.out tests\data\test.tiny-embed.txt)) {
        "pktito-c embed: FAIL - the tiny embedder's differ from tests\data\test.tiny-embed.txt"; exit 1
    }
}
"pktito-c embed: the tiny embedder's numbers are ref's"
if (-not $Embed -or -not (Test-Path $Embed)) { "test.wav: no $Embed - skipped" } else {
    foreach ($t in '', '-t 1 ') {
        cmd /c "pktito-c.exe embed $t-m `"$Embed`" --at 20 --seconds 4 tests\data\test.wav > tests\e.out"
        if (-not (same tests\e.out tests\data\test.b2.txt)) {
            "test.wav: FAIL - B2's embedding differs from tests\data\test.b2.txt"; exit 1
        }
    }
    "test.wav: B2's embedding of 4 s is ref's"
}
Remove-Item tests\e.out

cmd /c "pktito-c.exe probs -m `"$Model`" tests\data\test.wav > tests\probs.out"
if (-not (same tests\probs.out tests\data\test.probs.txt)) {
    'test.wav: FAIL - VAD probabilities differ from tests\data\test.probs.txt'; exit 1
}
"test.wav: VAD probabilities are vadito's, bit for bit"
Remove-Item tests\probs.out
foreach ($v in @(@('v2', $V2), @('v3', $V3))) {
    $name, $f = $v
    if (-not $f -or -not (Test-Path $f)) { "test.wav: no $f - skipped"; continue }
    cmd /c "pktito-c.exe --json -m `"$f`" tests\data\test.wav > tests\t.json"
    if (-not (same tests\t.json "tests\data\test.$name.json")) {
        "test.wav: FAIL - $name transcript differs from tests\data\test.$name.json"; exit 1
    }
    "test.wav: $name transcript is ref's, every token and time"
    cmd /c "pktito-c.exe --fast --json -m `"$f`" tests\data\test.wav > tests\t.json"
    if (-not (same tests\t.json "tests\data\test.$name.fast.json")) {
        "test.wav: FAIL - $name --fast transcript differs from tests\data\test.$name.fast.json"; exit 1
    }
    "test.wav: $name transcript in the fast mode is ref's"
    Remove-Item tests\t.json
}

# check-c.sh's minute of two LibriSpeech readers in conversation: the
# diarizer's stretches of speech, and v2's words with their speakers
if (-not $Diar -or -not (Test-Path $Diar)) { "conv2.wav: no $Diar - skipped" }
else {
    cmd /c "pktito-c.exe speakers -m `"$Diar`" tests\data\conv2.wav > tests\t.txt"
    if (-not (same tests\t.txt tests\data\conv2.speakers.txt)) {
        "conv2.wav: FAIL - the diarizer's stretches differ from tests\data\conv2.speakers.txt"; exit 1
    }
    "conv2.wav: the diarizer's stretches of speech are ref's"
    # the held run as the recording is heard, against it read whole
    run "tests\holdcheck.exe `"$Diar`" tests\data\conv2.wav"
    Remove-Item tests\t.txt
    if (-not $V2 -or -not (Test-Path $V2)) { "conv2.wav: no $V2 - skipped" }
    else {
        cmd /c "pktito-c.exe --speakers --json -m `"$V2`" -m `"$Diar`" tests\data\conv2.wav > tests\t.json"
        if (-not (same tests\t.json tests\data\conv2.v2.json)) {
            "conv2.wav: FAIL - v2 --speakers transcript differs from tests\data\conv2.v2.json"; exit 1
        }
        "conv2.wav: v2 transcript's words and speakers are ref's"
        Remove-Item tests\t.json
        foreach ($x in 'txt', 'srt', 'vtt') {
            $o = if ($x -eq 'txt') { '' } else { "--$x" }
            cmd /c "pktito-c.exe $o -m `"$V2`" -m `"$Diar`" tests\data\conv2.wav > tests\t.$x"
            if (-not (same tests\t.$x tests\data\conv2.v2.$x)) {
                "conv2.wav: FAIL - v2 --speakers $x differs from tests\data\conv2.v2.$x"; exit 1
            }
            Remove-Item tests\t.$x
        }
        "conv2.wav: v2 --speakers sentences, SRT and WebVTT are ref's"
        # --speakers alone finds the diarizer where it is models\'s, and without it no one is named
        if ($Diar -eq 'models\nemotron-3-diarization.pkf') {
            cmd /c "pktito-c.exe --speakers -m `"$V2`" tests\data\conv2.wav > tests\t.txt"
            $found = same tests\t.txt tests\data\conv2.v2.txt
            cmd /c "pktito-c.exe -m `"$V2`" tests\data\conv2.wav > tests\t.txt"
            $unasked = [bool](Select-String -Path tests\t.txt -Pattern '^Speaker ' -Quiet)
            Remove-Item tests\t.txt
            if (-not $found -or $unasked) {
                "conv2.wav: FAIL - --speakers did not find models\'s diarizer, or it ran unasked"; exit 1
            }
        }
        # check-c.sh's --speakers down a pipe: the file's document
        $q = 'tests\spkpipe'
        cmd /c "tests\streamcheck.exe tests\data\conv2.wav 48000 $q-48k.wav $q-16k.wav"
        $ok = -not $LASTEXITCODE
        foreach ($w in 'tests\data\conv2.wav', "$q-48k.wav") {
            if ($ok) { cmd /c "pktito-c.exe --speakers --json -m `"$V2`" -m `"$Diar`" - < $w > $q-a.json"; $ok = -not $LASTEXITCODE }
            if ($ok) { cmd /c "type $w | pktito-c.exe --speakers --json -m `"$V2`" -m `"$Diar`" - > $q-b.json"; $ok = -not $LASTEXITCODE }
            $ok = $ok -and (same "$q-a.json" "$q-b.json")
        }
        Remove-Item "$q-48k.wav", "$q-16k.wav", "$q-a.json", "$q-b.json" -ErrorAction SilentlyContinue
        if (-not $ok) { "conv2.wav: FAIL - --speakers down a pipe is not the file's document"; exit 1 }
        'conv2.wav: --speakers down a pipe at 16 and 48 kHz, as the file reads'
    }
}

# check-c.sh's --stream at 8 and 48 kHz, against the same samples resampled first
$s = 'tests\streamcheck'
foreach ($hz in 8000, 48000) {
    cmd /c "tests\streamcheck.exe tests\data\test.wav $hz $s-in.wav $s-16k.wav"
    $ok = -not $LASTEXITCODE
    if ($ok) { cmd /c "pktito-c.exe --stream --json -m `"$Model`" $s-in.wav > $s-in.json"; $ok = -not $LASTEXITCODE }
    if ($ok) { cmd /c "pktito-c.exe --stream --json -m `"$Model`" $s-16k.wav > $s-16k.json"; $ok = -not $LASTEXITCODE }
    $ok = $ok -and ((Get-Item "$s-in.json").Length -gt 0) -and (same "$s-in.json" "$s-16k.json")
    if (-not $ok) { "pktito-c --stream: FAIL at $hz Hz - not the lines of the same samples resampled first"; exit 1 }
    "pktito-c --stream: test.wav at $hz Hz, resampled as it streams, as resampled first"
}
Remove-Item "$s-in.wav", "$s-16k.wav", "$s-in.json", "$s-16k.json"

# check-c.sh's pipe, through cmd's, which passes the bytes as they are; the
# file as stdin too, which seeks, so that both documents are named "-"
$p = 'tests\pipecheck'
cmd /c "tests\streamcheck.exe tests\data\test.wav 48000 $p-48k.wav $p-16k.wav"
$ok = -not $LASTEXITCODE
foreach ($w in 'tests\data\test.wav', "$p-48k.wav") {
    if ($ok) { cmd /c "pktito-c.exe --json -m `"$Model`" - < $w > $p-a.json"; $ok = -not $LASTEXITCODE }
    if ($ok) { cmd /c "type $w | pktito-c.exe --json -m `"$Model`" - > $p-b.json"; $ok = -not $LASTEXITCODE }
    $ok = $ok -and (same "$p-a.json" "$p-b.json")
}
if ($ok) {
    $v = cmd /c "type tests\data\test.wav | pktito-c.exe -v -m `"$Model`" - 2>&1 > NUL"
    $ok = ($v -join ' ') -match 'transcribed as it is read'
}
Remove-Item "$p-48k.wav", "$p-16k.wav", "$p-a.json", "$p-b.json" -ErrorAction SilentlyContinue
if (-not $ok) { "pktito-c -: FAIL - a pipe's lines are not the file's, or it was not transcribed as it was read"; exit 1 }
"pktito-c -: a pipe at 16 and 48 kHz, transcribed as it is read, as the file reads"

# Line by line, as PowerShell gives a program's output, without the line
# ends (examples/transcribe writes the C runtime's CR LF) and less the two
# times it puts before a chunk's text, then joined: the example writes a
# chunk a line, the CLI a sentence. -cne, since -ne ignores case.
$ex = cmd /c "examples\transcribe.exe `"$Model`" tests\data\test.wav" | ForEach-Object { ($_ -split ' ', 3)[2] }
$cli = cmd /c "pktito-c.exe --no-context --no-retry -m `"$Model`" tests\data\test.wav"
if ((($ex -join ' ') -replace ' +', ' ') -cne (($cli -join ' ') -replace ' +', ' ')) { "examples/transcribe: FAIL - not the CLI's transcript"; exit 1 }
"examples/transcribe: the CLI's transcript without the context and the retry, through the library alone"
'check-c: all passed'
