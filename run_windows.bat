@echo off
REM FaceID Windows launcher - double-click to run
REM Creates venv (if missing), installs requirements, starts app and opens browser

pushd "%~dp0"
echo Running FaceID launcher from %CD%

REM Find Python executable: prefer py -3 if available
where py >nul 2>&1
if errorlevel 1 (
  where python >nul 2>&1
  if errorlevel 1 (
    echo Python 3 not found in PATH. Install Python 3.9+ and re-run.
    pause
    exit /b 1
  ) else (
    set "PYEXEC=python"
  )
) else (
  set "PYEXEC=py -3"
)

REM Create venv if it does not exist
if not exist "venv\Scripts\activate.bat" (
  echo Creating virtual environment (venv)...
  %PYEXEC% -m venv venv
  if errorlevel 1 (
    echo Failed to create virtual environment. Aborting.
    pause
    exit /b 1
  )
)

REM Activate venv for this script
call venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing requirements (may take a while)...
pip install -r requirements.txt
if errorlevel 1 (
  echo Warning: pip install returned an error. You may need to install dependencies manually.
)

REM Start the Gradio app in a new window so this script can continue to open the browser
echo Starting FaceID app in a new window...
REM Run python and if it exits quickly, show a message and wait for a keypress so the window doesn't close immediately
REM Redirect stdout/stderr to a log file so we can inspect errors if Python exits immediately
start "FaceID" cmd /k "echo Running FaceID... & "%~dp0venv\Scripts\python.exe" -m app.main 1>"%~dp0app_run.log" 2>&1 & echo. & echo FaceID process exited. See %~dp0app_run.log for details. & type "%~dp0app_run.log" & echo. & echo Press any key to close this window... & pause"

REM Wait for the server to accept connections on 127.0.0.1:7860 before opening the browser
echo Waiting for FaceID server to become reachable on 127.0.0.1:7860 ...
set /a COUNT=0
set /a MAX=60
:waitloop
powershell -noprofile -command "try{ $c=New-Object System.Net.Sockets.TcpClient('127.0.0.1',7860); $c.Close(); exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
  echo Server reachable after %COUNT% seconds.
  start "" "http://127.0.0.1:7860"
) else (
  if %COUNT% GEQ %MAX% (
    echo Timeout waiting for server (%MAX% seconds). Opening browser anyway.
    start "" "http://127.0.0.1:7860"
  ) else (
    timeout /t 1 /nobreak >nul
    set /a COUNT+=1
    goto waitloop
  )
)

popd
exit /b 0
