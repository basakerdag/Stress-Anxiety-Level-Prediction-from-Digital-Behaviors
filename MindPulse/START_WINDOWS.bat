@echo off
setlocal
cd /d "%~dp0"
where node >nul 2>nul
if errorlevel 1 (
 echo Node.js bulunamadi. Node.js LTS kurun.
 pause
 exit /b 1
)
echo MindPulse - Expo SDK 58 kurulumu
if exist node_modules (
 echo Eski kutuphaneler temizleniyor...
 rmdir /s /q node_modules
)
if exist package-lock.json del /q package-lock.json
echo 1/3 Temel kutuphaneler yukleniyor...
call npm install --legacy-peer-deps
if errorlevel 1 goto fail
echo 2/3 Expo ile uyumlu surumler ayarlaniyor...
call npx expo install --fix --npm
if errorlevel 1 goto fail
echo 3/3 Uygulama baslatiliyor...
call npx expo start --clear
pause
exit /b 0
:fail
echo Kurulum tamamlanamadi. Terminalin ekran goruntusunu gonderin.
pause
exit /b 1
