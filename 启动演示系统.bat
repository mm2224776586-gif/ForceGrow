@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 ForceGrow 三维结构拓扑生长实时交互演示系统...
.\.venv\Scripts\python.exe -m forcegrow.ui.app
