# Speaks the barge-in benchmark clips with built-in Windows voices (16 kHz WAV):
# one question that gets a long answer, and short phrases to interrupt it.
# Run:  powershell -ExecutionPolicy Bypass -File bench\make_bargein_clips.ps1
$ErrorActionPreference = "Stop"
$out = Join-Path $PSScriptRoot "data\bargein"
New-Item -ItemType Directory -Force $out | Out-Null

$clips = [ordered]@{
    "question"    = "Describe this picture in detail."
    "interrupt_0" = "Wait, stop."
    "interrupt_1" = "Hold on a second."
    "interrupt_2" = "Actually, never mind."
    "interrupt_3" = "Sorry, one question."
}

Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
$i = 0
foreach ($name in $clips.Keys) {
    $synth.SelectVoice($voices[$i % $voices.Count])   # alternate voices
    $synth.SetOutputToWaveFile((Join-Path $out "$name.wav"), $format)
    $synth.Speak($clips[$name])
    $i++
}
$synth.SetOutputToNull()
$synth.Dispose()
Write-Host "Wrote $($clips.Count) clips to $out"
