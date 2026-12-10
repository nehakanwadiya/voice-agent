# Speaks the benchmark questions with a built-in Windows voice (16 kHz WAV).
# Run:  powershell -ExecutionPolicy Bypass -File bench\make_questions.ps1
$ErrorActionPreference = "Stop"
$out = Join-Path $PSScriptRoot "data\questions"
New-Item -ItemType Directory -Force $out | Out-Null

# Must match CASES in bench/ttfab_benchmark.py (same order).
$questions = @(
    "What color is the square?",
    "How many circles can you see?",
    "What word is written on the card?",
    "What shape is this?",
    "What number is shown?",
    "Which way is the arrow pointing?",
    "What color is the circle?",
    "Is the shape on the left a circle or a square?"
)

Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
for ($i = 0; $i -lt $questions.Count; $i++) {
    $synth.SetOutputToWaveFile((Join-Path $out ("q{0:D2}.wav" -f $i)), $format)
    $synth.Speak($questions[$i])
}
$synth.SetOutputToNull()
$synth.Dispose()
Write-Host "Wrote $($questions.Count) questions to $out"
