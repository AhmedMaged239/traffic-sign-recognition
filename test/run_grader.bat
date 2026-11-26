@echo off
REM Simulates the auto-grader on Windows:
REM   clone the committed repo -> fresh venv -> pip install req.txt
REM   -> "python predict.py --input-dir ... --output-csv predictions.csv" -> check the CSV.
REM Usage (from anywhere): test\run_grader.bat
setlocal

set "TEST_DIR=%~dp0"
for %%I in ("%TEST_DIR%..") do set "REPO=%%~fI"
set "WORK=%TEMP%\grader_dry_run"
set "IMAGES=%TEST_DIR%sample_images"

where python >nul 2>nul
if errorlevel 1 (
    echo ERROR: python is not on PATH.
    exit /b 1
)
where git >nul 2>nul
if errorlevel 1 (
    echo ERROR: git is not on PATH.
    exit /b 1
)

echo [1/5] Cloning the committed repository into %WORK%\repo
if exist "%WORK%" rmdir /s /q "%WORK%"
git clone --quiet "%REPO%" "%WORK%\repo"
if errorlevel 1 goto fail
git -C "%REPO%" status --porcelain | findstr . >nul
if not errorlevel 1 echo WARNING: you have uncommitted changes; the grader and this test only see committed files.

echo [2/5] Creating a fresh virtual environment
python -m venv "%WORK%\venv"
if errorlevel 1 goto fail
call "%WORK%\venv\Scripts\activate.bat"
python -m pip install --quiet --upgrade pip

echo [3/5] Installing req.txt
cd /d "%WORK%\repo"
if exist req.txt (
    python -m pip install --quiet -r req.txt
) else (
    echo WARNING: req.txt is missing, falling back to requirements.txt
    python -m pip install --quiet -r requirements.txt
)
if errorlevel 1 goto fail

echo [4/5] python predict.py --input-dir "%IMAGES%" --output-csv predictions.csv
python predict.py --input-dir "%IMAGES%" --output-csv predictions.csv
if errorlevel 1 goto fail

echo [5/5] Checking predictions.csv
python "%TEST_DIR%check_predictions.py" "%IMAGES%" predictions.csv "%TEST_DIR%expected.csv"
if errorlevel 1 goto fail

echo.
echo DRY RUN OK. Output: %WORK%\repo\predictions.csv
exit /b 0

:fail
echo.
echo DRY RUN FAILED at the step above.
exit /b 1
