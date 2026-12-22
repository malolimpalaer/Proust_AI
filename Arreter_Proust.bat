@echo off
setlocal
echo Arret de Marcel Proust...

for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:"127.0.0.1:5002 .*LISTENING"') do (
  taskkill /PID %%p /F >nul 2>&1
)
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:"127.0.0.1:8000 .*LISTENING"') do (
  taskkill /PID %%p /F >nul 2>&1
)

echo.
echo Les serveurs sont arretes. La memoire des conversations est conservee.
timeout /t 3 /nobreak >nul
