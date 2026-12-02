@echo off
set LOG=C:\Users\spect\Desktop\Folder\FY Project\crowd_panic\logs\rocm_install.log
set PY=C:\Users\spect\Desktop\Folder\FY Project\crowd_panic\.venv\Scripts\python.exe
echo ===== START %DATE% %TIME% =====>>"%LOG%"
echo [1] Installing rocm[libraries,device-gfx1201]==10.2.0 >>"%LOG%"
"%PY%" -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx1201]==10.2.0" >>"%LOG%" 2>&1
echo [1] EXIT %ERRORLEVEL% %DATE% %TIME% >>"%LOG%"
if errorlevel 1 exit /b 1
echo [2] Installing torch torchvision torchaudio ROCm 10.2 gfx1201 >>"%LOG%"
"%PY%" -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1201]==2.15.0+rocm10.2.0" "torchvision[device-gfx1201]==0.29.2+rocm10.2.0" "torchaudio==2.11.1+rocm10.2.0" >>"%LOG%" 2>&1
echo [2] EXIT %ERRORLEVEL% %DATE% %TIME% >>"%LOG%"
echo ===== END %DATE% %TIME% =====>>"%LOG%"
