#requires -Version 7.4
<#
.SYNOPSIS
    Client d'affichage et de contrôle pour alife_server.py (Artificial Life sur GPU).
.DESCRIPTION
    Le jeu tourne sur le serveur de jeu et n'écoute que sur 127.0.0.1:8766 (aucun port ouvert) : on passe par un tunnel SSH.
    Le plus simple : lancer A-Life avec le raccourci du bureau (lancer_alife.ps1), qui ouvre ce tunnel, puis ce client.
    Sinon, tunnel à la main : ssh -N -L 8766:127.0.0.1:8766 $env:ALIFE_COMPTE@$env:ALIFE_HOTE
.EXAMPLE
    pwsh -File .\alife_client.ps1 -Pseudo Zoé
    pwsh -File .\alife_client.ps1 -Server 127.0.0.1 -Port 8766
#>
[CmdletBinding()]
param(
    [string]$Server = '127.0.0.1',
    [int]$Port = 8766,
    [string]$Pseudo = ''              # retrouve son personnage (sac, camp, objets) d'une partie à l'autre, comme dans le client web
)

$ErrorActionPreference = 'Stop'
$uri    = [Uri]"ws://${Server}:$Port"
$utf8   = [System.Text.UTF8Encoding]::new($false)
$ESC    = [char]27
$stdout = [Console]::OpenStandardOutput()      # flux brut : les octets UTF-8 du serveur partent tels quels

$keyMap = @{
    [ConsoleKey]::F = 'FOOD'
    [ConsoleKey]::M = 'METEOR'
    [ConsoleKey]::P = 'PREDATOR'
    [ConsoleKey]::D = 'DINO'
    [ConsoleKey]::T = 'WARP'
    [ConsoleKey]::R = 'RESET'
    [ConsoleKey]::D1 = 'RAIN';    [ConsoleKey]::NumPad1 = 'RAIN'
    [ConsoleKey]::D2 = 'DROUGHT'; [ConsoleKey]::NumPad2 = 'DROUGHT'
    [ConsoleKey]::D3 = 'FIRE';    [ConsoleKey]::NumPad3 = 'FIRE'
    [ConsoleKey]::D4 = 'PLAGUE';  [ConsoleKey]::NumPad4 = 'PLAGUE'
    [ConsoleKey]::Spacebar = 'PAUSE'
    [ConsoleKey]::Add = 'FASTER';      [ConsoleKey]::OemPlus = 'FASTER'
    [ConsoleKey]::Subtract = 'SLOWER'; [ConsoleKey]::OemMinus = 'SLOWER'
    [ConsoleKey]::Tab = 'FOLLOW'
    [ConsoleKey]::Escape = 'UNFOLLOW'
    [ConsoleKey]::C = 'MAP'
    [ConsoleKey]::I = 'POSSESS'
    [ConsoleKey]::E = 'GATHER'
    [ConsoleKey]::G = 'STASH'
    [ConsoleKey]::H = 'EAT'
    [ConsoleKey]::D5 = 'CRAFT lance';   [ConsoleKey]::NumPad5 = 'CRAFT lance'
    [ConsoleKey]::D6 = 'CRAFT manteau'; [ConsoleKey]::NumPad6 = 'CRAFT manteau'
    [ConsoleKey]::D7 = 'CRAFT gourde';  [ConsoleKey]::NumPad7 = 'CRAFT gourde'
    [ConsoleKey]::D8 = 'CRAFT sac';     [ConsoleKey]::NumPad8 = 'CRAFT sac'
    [ConsoleKey]::D9 = 'CRAFT baume';   [ConsoleKey]::NumPad9 = 'CRAFT baume'
    [ConsoleKey]::A = 'FLY'           # décoller / atterrir (créature ailée)
    [ConsoleKey]::Y = 'HEAL'          # soigner : consomme un baume
    [ConsoleKey]::B = 'SPONSOR'
    [ConsoleKey]::N = 'SCENARIO'
    [ConsoleKey]::O = 'NEXTMAP'
    [ConsoleKey]::V = 'TIMELAPSE'
    [ConsoleKey]::X = 'TUTO SKIP'
    [ConsoleKey]::U = 'MATE'          # choisir le partenaire ; ensuite 1, 2, 3 choisissent (le serveur sait qu'un choix est ouvert)
    [ConsoleKey]::K = 'PARTIE'        # nouvelle partie (quête en 4 actes) (serveur lancé avec --partie)
    [ConsoleKey]::PageUp = 'ZOOM 0.8'
    [ConsoleKey]::PageDown = 'ZOOM 1.25'
    [ConsoleKey]::S = 'SAVE'
    [ConsoleKey]::L = 'LOAD'
    [ConsoleKey]::LeftArrow  = 'MOVE -1 0'      # caméra
    [ConsoleKey]::RightArrow = 'MOVE 1 0'
    [ConsoleKey]::UpArrow    = 'MOVE 0 -1'
    [ConsoleKey]::DownArrow  = 'MOVE 0 1'
}

$charMap = @{ '+' = 'FASTER'; '-' = 'SLOWER'; '1' = 'RAIN'; '2' = 'DROUGHT'; '3' = 'FIRE'; '4' = 'PLAGUE'
              '5' = 'CRAFT lance'; '6' = 'CRAFT manteau'; '7' = 'CRAFT gourde'; '8' = 'CRAFT sac'; '9' = 'CRAFT baume' }

function Write-Raw([string]$Text) {
    $b = $utf8.GetBytes($Text)
    $stdout.Write($b, 0, $b.Length)
    $stdout.Flush()
}

function Get-LegendBytes([string]$Status) {
    $lines = @(
        # L'essentiel en tête de ligne : une fenêtre étroite coupe la fin
        " [Q] Quitter  [Flèches] Caméra, ou aller N/S/E/O  [I] Incarner (ta lignée) / dieu  [U] Partenaire puis [1-3]  [K] Nouvelle partie  [Tab] Suivre  [Échap] Lâcher / annuler  [PgHaut/PgBas] Zoom  [C] Carte  [B] Parrainer  [X] Masquer le guide",
        " Pouvoirs au viseur : [F] Nourriture [1] Pluie [P] Renards [2] Sécheresse [3] Incendie [D] Dinos [4] Épidémie [M] Météore   [Espace] Pause [+/-] Vitesse [T] Warp",
        " Personnage : [E] Récolter [G] Camp/stocker [H] Manger [Y] Soigner [A] Voler [5-9] Lance Manteau Gourde Sac Baume   Monde, 2 appuis : [R] Nouveau [N] Scénario [L] Charger   [S] Sauver [V] Timelapse   $Status"
    )
    $max = [Math]::Max(1, [Console]::WindowWidth - 1)
    $out = ''
    foreach ($text in $lines) {
        if ($text.Length -gt $max) { $text = $text.Substring(0, $max) }
        # \r\n + ligne de légende sur fond sombre, effacée jusqu'au bord
        $out += "`r`n$ESC[0m$ESC[48;2;30;30;46m$ESC[38;2;205;214;244m$text$ESC[K"
    }
    # efface ce qui traîne dessous, fin de mise à jour synchronisée
    $utf8.GetBytes("$out$ESC[0m$ESC[J$ESC[?2026l")
}

function Send-Command($Socket, [string]$Text, $Token) {
    if ($Socket.State -ne [System.Net.WebSockets.WebSocketState]::Open) { return }
    $seg = [ArraySegment[byte]]::new($utf8.GetBytes($Text))
    [void]$Socket.SendAsync($seg, [System.Net.WebSockets.WebSocketMessageType]::Text, $true, $Token).Wait(1000)
}

# Lit les touches en attente sans bloquer ; renvoie $false si l'utilisateur veut quitter.
function Read-Keys($Socket, $Token, [ref]$Status) {
    while ([Console]::KeyAvailable) {
        $k = [Console]::ReadKey($true)
        $ctrlC = $k.Key -eq [ConsoleKey]::C -and ($k.Modifiers -band [ConsoleModifiers]::Control)
        if ($k.Key -eq [ConsoleKey]::Q -or $ctrlC) { return $false }
        $cmd = $keyMap[$k.Key]
        if (-not $cmd) { $cmd = $charMap[[string]$k.KeyChar] }   # selon la disposition du clavier
        if ($cmd -and $Socket) {
            Send-Command $Socket $cmd $Token
            if ($cmd -notlike 'MOVE*' -and $cmd -notlike 'ZOOM*') { $Status.Value = "-> $cmd envoyé" }
        }
    }
    return $true
}

$oldEncoding = [Console]::OutputEncoding
$oldCtrlC    = [Console]::TreatControlCAsInput
$homeBytes   = $utf8.GetBytes("$ESC[?2026h$ESC[H")     # début de mise à jour synchronisée + curseur en (0,0)
$buffer      = [byte[]]::new(256KB)
$frame       = [System.IO.MemoryStream]::new(1MB)
$ws = $null; $cts = $null
$running = $true

try {
    [Console]::OutputEncoding = $utf8
    [Console]::TreatControlCAsInput = $true            # Ctrl+C passe par notre sortie propre
    [Console]::CursorVisible = $false
    Write-Raw "$ESC[?1049h$ESC[2J$ESC[H"               # écran alternatif : le terminal est restauré à la sortie

    while ($running) {
        # ───────── Connexion (non bloquante : Q reste actif) ─────────
        $ws  = [System.Net.WebSockets.ClientWebSocket]::new()
        $cts = [System.Threading.CancellationTokenSource]::new()
        $ws.Options.KeepAliveInterval = [TimeSpan]::FromSeconds(20)
        # Compression permessage-deflate : divise fortement le débit des frames ANSI
        $ws.Options.DangerousDeflateOptions = [System.Net.WebSockets.WebSocketDeflateOptions]::new()
        Write-Raw "$ESC[2J$ESC[H Connexion à $uri ...  (Q pour quitter)"
        $status  = ''
        $connect = $ws.ConnectAsync($uri, $cts.Token)
        while ($running -and -not $connect.IsCompleted) {
            $running = Read-Keys $null $null ([ref]$status)
            Start-Sleep -Milliseconds 30
        }
        if ($running -and $ws.State -ne [System.Net.WebSockets.WebSocketState]::Open) {
            $why = if ($connect.Exception) { $connect.Exception.GetBaseException().Message } else { 'connexion refusée' }
            Write-Raw "`r`n Échec : $why`r`n Nouvelle tentative dans 2 s..."
            $until = [DateTime]::UtcNow.AddSeconds(2)
            while ($running -and [DateTime]::UtcNow -lt $until) {
                $running = Read-Keys $null $null ([ref]$status)
                Start-Sleep -Milliseconds 30
            }
        }

        # ───────── Boucle d'affichage ─────────
        if ($running -and $ws.State -eq [System.Net.WebSockets.WebSocketState]::Open) {
            $w = 0; $h = 0
            if ($Pseudo) { Send-Command $ws "NAME $Pseudo" $cts.Token }
            $legend  = Get-LegendBytes ''
            $segment = [ArraySegment[byte]]::new($buffer)
            $recv    = $ws.ReceiveAsync($segment, $cts.Token)
            $frame.SetLength(0)
            try {
                while ($running) {
                    $running = Read-Keys $ws $cts.Token ([ref]$status)

                    # La fenêtre a changé : on prévient le serveur, qui adapte sa résolution de rendu
                    if ([Console]::WindowWidth -ne $w -or [Console]::WindowHeight -ne $h) {
                        $w = [Console]::WindowWidth; $h = [Console]::WindowHeight
                        Send-Command $ws "SIZE $($w - 1) $($h - 5)" $cts.Token   # 5 lignes réservées : télémétrie, état, 3 de légende
                        Write-Raw "$ESC[2J"
                        $legend = Get-LegendBytes $status
                    }
                    if ($status) { $legend = Get-LegendBytes $status; $status = '' }

                    # Attend au plus 15 ms un morceau de frame : le clavier reste réactif même sans frame (WARP)
                    if ($recv.Wait(15)) {
                        $r = $recv.Result
                        if ($r.MessageType -eq [System.Net.WebSockets.WebSocketMessageType]::Close) { break }
                        $frame.Write($buffer, 0, $r.Count)
                        if ($r.EndOfMessage) {
                            # Une seule écriture par frame : home + image + légende => aucun scintillement
                            $stdout.Write($homeBytes, 0, $homeBytes.Length)
                            $stdout.Write($frame.GetBuffer(), 0, [int]$frame.Length)
                            $stdout.Write($legend, 0, $legend.Length)
                            $stdout.Flush()
                            $frame.SetLength(0)
                        }
                        $recv = $ws.ReceiveAsync($segment, $cts.Token)
                    }
                }
            }
            catch {
                Write-Raw "$ESC[?2026l$ESC[0m$ESC[2J$ESC[H Connexion perdue : $($_.Exception.GetBaseException().Message)"
                Start-Sleep -Seconds 1
            }
        }

        # ───────── Fermeture de cette connexion ─────────
        if ($ws.State -eq [System.Net.WebSockets.WebSocketState]::Open) {
            try { [void]$ws.CloseOutputAsync('NormalClosure', 'bye', [System.Threading.CancellationToken]::None).Wait(1000) } catch { }
        }
        $cts.Cancel()
        $ws.Dispose(); $cts.Dispose()
    }
}
finally {
    Write-Raw "$ESC[?2026l$ESC[0m$ESC[?1049l"         # quitte l'écran alternatif
    [Console]::CursorVisible = $true
    [Console]::TreatControlCAsInput = $oldCtrlC
    [Console]::OutputEncoding = $oldEncoding
}
