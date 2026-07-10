@echo off
REM Windows批处理脚本 - 运行单个DomainNet实验

cd Dif_dataset\main_code

REM 设置数据路径（根据你的实际路径修改）
set DOMAINNET_META=E:\Git\实验\fsdownload\data\domainnet_controlled
set DOMAINNET_IMAGES=E:\Git\实验\fsdownload\data\domainnet

REM 运行实验 - 修改 --approach 参数来测试不同方法
python main_domainnet.py ^
  --gpu 0 ^
  --seed 0 ^
  --approach my_method ^
  --network resnet18 ^
  --nepochs 100 ^
  --batch-size 128 ^
  --lr 0.05 ^
  --num-tasks 10 ^
  --domainnet-path "%DOMAINNET_META%" ^
  --domainnet-image-base-path "%DOMAINNET_IMAGES%" ^
  --output-dir "../../outputs/test_run"

echo 实验完成！
pause
