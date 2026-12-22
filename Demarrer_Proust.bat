@echo off
setlocal
title Marcel Proust - Conversation vocale

set "VOICE_APP=C:\AI\Proust_Voice\app"
set "BRAIN_APP=C:\AI\Proust_AI\app"
set "VOICE_PY=C:\AI\Proust_Voice\.venv\Scripts\python.exe"
set "BRAIN_PY=C:\AI\Proust_AI\.venv\Scripts\python.exe"

echo ============================================================
echo   MARCEL PROUST - DEMARRAGE
echo ============================================================
echo.

if not exist "%VOICE_PY%" (
  echo [ERREUR] Environnement vocal introuvable : %VOICE_PY%
  pause & exit /b 1
)
if not exist "%BRAIN_PY%" (
  echo [ERREUR] Environnement du cerveau introuvable : %BRAIN_PY%
  pause & exit /b 1
)

echo [1/2] Demarrage de la voix (XTTS-v2, port 5002)...
start "Proust - Voix XTTS" /min /d "%VOICE_APP%" "%VOICE_PY%" tts_server.py

echo     Attente du chargement de la voix (environ 15 s)...
timeout /t 15 /nobreak >nul

echo [2/2] Demarrage du cerveau (Gemma 2 9B + LoRA Proust)...
start "Proust - Cerveau" /min /d "%BRAIN_APP%" "%BRAIN_PY%" voice_server.py

echo.
echo     Le navigateur s'ouvrira des que le modele sera pret.
echo     Premier chargement : 1 a 3 minutes.
echo.
echo     Pour arreter : lancez Arreter_Proust.bat
echo     (ou fermez les fenetres "Proust - Voix XTTS" et "Proust - Cerveau").
echo.
pause
