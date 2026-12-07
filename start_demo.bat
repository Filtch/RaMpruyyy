@echo off
cd /d "%~dp0"
echo Starting LLM Chatbot Security Auditor Portal...
start "" http://127.0.0.1:5000/
python api_server.py
pause
