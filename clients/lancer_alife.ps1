#requires -Version 7
<#
.SYNOPSIS
    Lance A-Life sur le serveur de jeu et l'ouvre dans le navigateur, en un clic.
.DESCRIPTION
    Ouvre un tunnel SSH (aucun port à ouvrir sur le serveur), y démarre le serveur du jeu en local,
    attend qu'il réponde, puis ouvre http://localhost:<port>/. Si le jeu tourne déjà, ouvre juste le navigateur.
    Pour arrêter le jeu : fermer la fenêtre SSH réduite dans la barre des tâches.
.EXAMPLE
    pwsh -File .\lancer_alife.ps1
    pwsh -File .\lancer_alife.ps1 -Taille medium
    pwsh -File .\lancer_alife.ps1 -Partie          # prototype : quête en 4 actes en ère glaciaire, avec télémétrie
.NOTES
    Le serveur et le compte SSH se règlent une fois pour toutes, hors du dépôt (public) :
    setx ALIFE_HOTE <nom du serveur> ; setx ALIFE_COMPTE <compte SSH>
#>
param(
    [string]$Hote = $env:ALIFE_HOTE,
    [string]$Compte = $env:ALIFE_COMPTE,
    [int]$Port = 8766,
    [ValidateSet('small', 'medium', 'large')][string]$Taille = 'large',
    [switch]$Partie
)

$url = "http://localhost:$Port/"

function Show-Erreur([string]$Texte) {
    # Lancé depuis un raccourci, la fenêtre PowerShell est cachée : l'erreur doit s'afficher dans une boîte de dialogue
    Add-Type -AssemblyName PresentationFramework
    [void][System.Windows.MessageBox]::Show($Texte, 'A-Life', 'OK', 'Error')
}

function Test-Jeu {
    # Le jeu actuel sert app.js comme du JavaScript : une ancienne version, ou un autre programme sur ce port, n'est pas pris pour lui
    try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "${url}app.js").Headers['Content-Type'] -like 'text/javascript*' } catch { $false }
}

if (-not $Hote -or -not $Compte) {
    Show-Erreur ("Serveur de jeu non réglé.`n`nDans PowerShell, une seule fois :`n" +
        "setx ALIFE_HOTE <nom du serveur>`nsetx ALIFE_COMPTE <compte SSH>`n`nPuis relance A-Life.")
    exit 1
}

if (-not (Test-Jeu)) {
    # Jeu déjà lancé sur le serveur (nohup, voir CLAUDE.md) : on ne garde que le tunnel ; sinon on le lance (bash : le shell du serveur n'est pas bash)
    $jeu = ".venv/bin/python alife_server.py --size $Taille --host 127.0.0.1 --port $Port" + $(if ($Partie) { ' --partie' } else { '' })
    $distant = "bash -c 'cd ~/alife; ss -ltn | grep -q :$Port && exec sleep infinity; exec $jeu'"
    $ssh = Start-Process ssh -PassThru -WindowStyle Minimized -ArgumentList (
        "-t -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L ${Port}:127.0.0.1:${Port} $Compte@$Hote `"$distant`"")
    $limite = (Get-Date).AddSeconds(90)                      # démarrage de PyTorch et du monde : ~10 s sur le serveur de jeu
    while (-not (Test-Jeu)) {
        if ($ssh.HasExited) {
            Show-Erreur ("La connexion SSH vers $Compte@$Hote s'est fermée avant que le jeu démarre.`n`n" +
                "Cause la plus probable : le port $Port de ce PC est déjà utilisé, par exemple par une ancienne fenêtre SSH du jeu encore ouverte. " +
                "Ferme-la, puis relance A-Life.`n`nSinon, vérifie que $Hote est allumé.")
            exit 1
        }
        if ((Get-Date) -gt $limite) {
            Show-Erreur "Le jeu n'a pas répondu en 90 secondes.`n`nLa fenêtre SSH réduite dans la barre des tâches affiche peut-être une erreur."
            exit 1
        }
        Start-Sleep -Milliseconds 700
    }
}
Start-Process $url
