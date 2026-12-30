@echo off
title YOLOv8 Accident Detection & CCTV Alert System - Batch C13
color 0A
cls
echo ======================================================================
echo   G. PULLAIAH COLLEGE OF ENGINEERING AND TECHNOLOGY (AUTONOMOUS)
echo   DEPARTMENT OF ELECTRONICS AND COMMUNICATION ENGINEERING
echo   PROJECT BATCH C13 - ACADEMIC YEAR 2026
echo ======================================================================
echo   TITLE: YOLO-Based Real-Time Accident Detection and Severity Analysis
echo          with Automated CCTV Alert System
echo   PROJECT GUIDE: Mrs. A. SWETHA RANI M. Tech., (Ph.D)
echo   BATCH MEMBERS:
echo     - SHAIK MOHAMMED AYAANUDDIN (23ATA04155)
echo     - SHAIK AZHAR BAIG (23ATA04152)
echo     - SYED AHMED (23ATAO4167)
echo     - SHAIK FAROOQ (23ATAO4156)
echo ======================================================================
echo.
echo Starting Web Dashboard and Surveillance Engine on http://localhost:5000 ...
echo Press Ctrl+C in this window to stop the server.
echo.

where py >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    py -3.9 app.py
) else (
    python app.py
)

pause
