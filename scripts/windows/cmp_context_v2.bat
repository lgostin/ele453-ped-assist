@echo off
REM Score Model 1 v1 and v2 on the same seg_v2 test images (pixel IoU per source).
cd /d "%~dp0\..\.."
if "%PED_ASSIST_DATA_ROOT%"=="" set PED_ASSIST_DATA_ROOT=C:\ele453project\d
.venv\Scripts\python.exe -u models\context\eval_seg.py --weights artifacts\weights\context\lraspp_mbv3_all_384\best.pt --seg seg_v2 --out artifacts\runs\context\lraspp_mbv3_all_384_v2\cmp_v1_on_seg_v2.json > logs\cv2_4_cmp.log 2>&1
.venv\Scripts\python.exe -u models\context\eval_seg.py --weights artifacts\runs\context\lraspp_mbv3_all_384_v2\best.pt --seg seg_v2 --out artifacts\runs\context\lraspp_mbv3_all_384_v2\cmp_v2_on_seg_v2.json >> logs\cv2_4_cmp.log 2>&1
echo DONE >> logs\cv2_4_cmp.log
