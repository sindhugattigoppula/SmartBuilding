@echo off
echo ============================================================
echo   HONEYWELL ECO-LOOP BUILDING AGENTS — LIVE BMS DEMO
echo ============================================================
echo.
echo Launching Parallel EnergyPlus Simulations (Baseline + AI)...
start "Parallel Simulation Engine" cmd /k "set PYTHONPATH=.&& python scripts/run_parallel.py"

echo Waiting 3 seconds for log initializations...
timeout /t 3 /nobreak > NUL

echo Launching Enterprise BMS Console...
start "Live BMS Dashboard" cmd /k "set PYTHONPATH=.&& streamlit run src/dashboard/app_pro.py"

echo.
echo Demo launched! Both windows are active.
