@echo off
rem Windows launcher (CMD / PowerShell):  roguebot.cmd play --game-dir "C:\Games\MonsterLily"
setlocal
set "HERE=%~dp0"
set "PYTHONPATH=%HERE%;%PYTHONPATH%"
where py >nul 2>nul
if %ERRORLEVEL%==0 (
  py -3 -m roguebot %*
) else (
  python -m roguebot %*
)
endlocal
