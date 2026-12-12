@echo off
setlocal EnableExtensions

rem Stok Talep Tahmin - Windows baslatici. Test/CI anahtari: BASLAT_NO_RUN=1 ise kurulum yapilir ama Streamlit baslatilmaz.
cd /d "%~dp0"
title Stok Talep Tahmin
echo === Stok Talep Tahmin ===

set "PY="
py -3 --version >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if not defined PY (
    python --version >nul 2>&1
    if not errorlevel 1 set "PY=python"
)
if not defined PY goto :nopython

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo.
    echo HATA: Python 3.11 veya ustu gerekli. https://www.python.org/downloads/ adresinden guncel surumu kurun.
    echo Kurulumda "Add python.exe to PATH" kutusunu isaretlemeyi unutmayin.
    goto :fail
)

if not exist ".venv\Scripts\python.exe" (
    echo Sanal ortam olusturuluyor ^(.venv^)...
    if exist ".venv" rmdir /s /q ".venv"
    %PY% -m venv .venv
    if errorlevel 1 (
        echo HATA: Sanal ortam olusturulamadi.
        goto :fail
    )
)
set "VPY=.venv\Scripts\python.exe"

set "NEEDINSTALL=1"
if exist ".venv\req.stamp" (
    fc /b "requirements.txt" ".venv\req.stamp" >nul 2>&1
    if not errorlevel 1 set "NEEDINSTALL=0"
)
if "%NEEDINSTALL%"=="1" (
    echo Gerekli paketler kuruluyor ^(ilk seferde 5-10 dakika surebilir^)...
    "%VPY%" -m pip install --upgrade pip >nul 2>&1
    "%VPY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo HATA: Paket kurulumu basarisiz. Internet baglantinizi kontrol edin.
        goto :fail
    )
    copy /y "requirements.txt" ".venv\req.stamp" >nul
)

set "NEEDDATA=0"
if not exist "data\processed\weekly.parquet" set "NEEDDATA=1"
if not exist "data\processed\items.parquet" set "NEEDDATA=1"
if "%NEEDDATA%"=="1" (
    echo Veri hazirlaniyor: indirme ve donusturme ^(yaklasik 1 dakika, internet gerekir^)...
    "%VPY%" -m src.data.download
    if errorlevel 1 (
        echo.
        echo HATA: Veri indirilemedi. Internet baglantinizi kontrol edip tekrar deneyin.
        goto :fail
    )
    "%VPY%" -m src.data.clean
    if errorlevel 1 (
        echo.
        echo HATA: Veri temizleme basarisiz.
        goto :fail
    )
)

if defined BASLAT_NO_RUN (
    echo BASLAT_NO_RUN ayarli: uygulama baslatilmadi.
    exit /b 0
)

echo.
echo Uygulama aciliyor: http://localhost:8501
echo Kapatmak icin bu pencereyi kapatin.
"%VPY%" -m streamlit run app\streamlit_app.py --server.headless false --browser.gatherUsageStats false
echo.
echo Uygulama durdu.
pause
exit /b 0

:nopython
echo.
echo HATA: Python bulunamadi.
echo 1^) https://www.python.org/downloads/ adresinden Python 3.11 veya ustunu indirin.
echo 2^) Kurulumda "Add python.exe to PATH" kutusunu isaretleyin.
echo 3^) Kurulumdan sonra Baslat.bat dosyasina yeniden cift tiklayin.
goto :fail

:fail
if not defined BASLAT_NO_RUN pause
exit /b 1
