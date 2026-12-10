# Makes the speech clips for the VAD benchmark with the voices built into Windows.
# Run:  powershell -ExecutionPolicy Bypass -File bench\make_vad_clips.ps1
$ErrorActionPreference = "Stop"
$out = Join-Path $PSScriptRoot "data\speech"
New-Item -ItemType Directory -Force $out | Out-Null

$sentences = @(
    "What am I holding in my hand right now?",
    "Can you tell me what color this cup is?",
    "Read the text on this page, please.",
    "Is the light in the room on or off?",
    "How many fingers am I showing you?",
    "Describe what you can see behind me.",
    "Okay, now look at this, and tell me what it is.",
    "Hello there.",
    "Yes.",
    "I think it is a book, but I am not completely sure.",
    "Which of these two pens is longer?",
    "Stop. Wait a second, let me move it closer."
)

Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)

$voices = $synth.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo.Name }
foreach ($voice in $voices) {
    $synth.SelectVoice($voice)
    $short = ($voice -split " ")[1]
    for ($i = 0; $i -lt $sentences.Count; $i++) {
        $path = Join-Path $out ("{0}_{1:D2}.wav" -f $short, $i)
        $synth.SetOutputToWaveFile($path, $format)
        $synth.Speak($sentences[$i])
    }
}
$synth.SetOutputToNull()
$synth.Dispose()
Write-Host "Wrote $((Get-ChildItem $out -Filter *.wav).Count) clips to $out"
