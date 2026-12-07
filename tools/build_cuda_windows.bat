@echo off
rem Windows build of the CUDA targets (the Makefile mixes gcc and nvcc objects,
rem which can't be linked together on Windows). nvcc compiles everything here,
rem using MSVC as the host compiler.
rem
rem   tools\build_cuda_windows.bat            build transformer_cuda_matmul.exe + GPU tests
rem   set CUDA_ARCH=sm_86 & tools\build_cuda_windows.bat   force an architecture
rem
rem Without CUDA_ARCH the architecture comes from the first GPU's compute
rem capability (7.5 -> sm_75), or sm_75 if nvidia-smi finds no GPU.
setlocal
cd /d "%~dp0.."

if not "%CUDA_ARCH%"=="" goto arch_done
set "GPU_CC="
for /f "usebackq delims=" %%a in (`nvidia-smi --query-gpu^=compute_cap --format^=csv^,noheader 2^>nul`) do if not defined GPU_CC set "GPU_CC=%%a"
if defined GPU_CC set "GPU_CC=%GPU_CC:.=%"
if defined GPU_CC set "GPU_CC=%GPU_CC: =%"
if defined GPU_CC (set "CUDA_ARCH=sm_%GPU_CC%") else (set "CUDA_ARCH=sm_75")
:arch_done
echo CUDA_ARCH=%CUDA_ARCH%

where cl >nul 2>nul
if errorlevel 1 (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
)
if not "%VSDIR%"=="" call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>nul || (echo error: MSVC cl.exe not found & exit /b 1)
where nvcc >nul 2>nul || (echo error: nvcc not found; install the CUDA Toolkit & exit /b 1)

set NVFLAGS=-O2 -arch=%CUDA_ARCH% -Iinclude -Xcompiler "/std:c11 /D_CRT_SECURE_NO_WARNINGS"

set C_SRC=src\helpers.c src\model.c src\normalization.c src\train.c src\tokenizer.c src\dataset.c
set CU_SRC=src\gpu_matmul.cu src\gpu_pipeline.cu

echo == transformer_cuda_matmul.exe ==
nvcc %NVFLAGS% -DUSE_GPU_MATMUL -o transformer_cuda_matmul.exe src\main.c %C_SRC% %CU_SRC% || exit /b 1

echo == test\gpu_matmul_test.exe ==
nvcc %NVFLAGS% -o test\gpu_matmul_test.exe test\gpu_matmul_test.c src\helpers.c src\gpu_matmul.cu || exit /b 1

echo == test\gpu_step_test.exe ==
nvcc %NVFLAGS% -DUSE_GPU_MATMUL -o test\gpu_step_test.exe test\gpu_step_test.c src\helpers.c src\model.c src\normalization.c src\train.c %CU_SRC% || exit /b 1

echo == test\adam_resume_test.exe ==
nvcc %NVFLAGS% -DUSE_GPU_MATMUL -o test\adam_resume_test.exe test\adam_resume_test.c src\helpers.c src\model.c src\normalization.c src\train.c %CU_SRC% || exit /b 1

echo build ok (%CUDA_ARCH%)
