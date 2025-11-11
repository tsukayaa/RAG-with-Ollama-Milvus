@echo off
setlocal
set "folder=C:\Users\User\Documents\SRIN Assignment 2\data\raw"

echo Opening documents in Microsoft Edge...
for %%f in ("%folder%\Doc1_safe.pdf" "%folder%\Doc2_safe.pdf" "%folder%\Doc3_safe.pdf" "%folder%\Doc4(optional).png" "%folder%\Doc5_safe.pdf" "%folder%\Doc6_safe_compressed.pdf" "%folder%\Doc7_safe.pdf") do (
    echo Opening %%~nxf ...
    start "" msedge "%%~f"
    timeout /t 1 >nul
)
echo All documents launched.
pause
