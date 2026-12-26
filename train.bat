@echo off
rem Continues from the newest model with a NEW run (weights only, fresh optimiser).
rem Stop with Ctrl+C. Runs are saved in goal-scoring-brain\training_runs.
cd /d "%~dp0goal-scoring-brain"
set GSB_FAST_PHYSICS=1
set GSB_GPU_F32=1
set GSB_GPU_ACT=1
set GSB_NET_F32=1
set GSB_GPU_DEFER=1
set GSB_SNAPSHOT_CACHE=5
set GSB_LR_SCALE=W2=0.15,Wp=0.5,Wv=1.0,C2=1.0
"%~dp0.venv\Scripts\python.exe" -u scripts\train_league_fast.py --i-understand-this-starts-training --config training\configs\v10h.json --init-from models\v10h_iter_000996.npz --workers 8 %*
pause
