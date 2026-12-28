@echo off
title SerpentID MobileNetV4 Training
cd /d "%~dp0"
if not exist .venv (
  py -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_mobilenetv4.py --epochs 30 --batch-size 16
pause
