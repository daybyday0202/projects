#!/bin/bash
# DomainNet 跨域类增量学习实验脚本

# 设置工作目录
cd "$(dirname "$0")/Dif_dataset/main_code"

# 设置数据路径（根据你的实际路径修改）
DOMAINNET_META="E:/Git/实验/fsdownload/data/domainnet_controlled"
DOMAINNET_IMAGES="E:/Git/实验/fsdownload/data/domainnet"

# 基础参数
GPU=0
SEED=0
NEPOCHS=100
BATCH_SIZE=128
LR=0.05
NUM_TASKS=10

# ============ 基线方法实验 ============

# 1. Finetuning (naive baseline)
python main_domainnet.py \
  --gpu $GPU --seed $SEED \
  --approach finetuning \
  --network resnet18 \
  --nepochs $NEPOCHS \
  --batch-size $BATCH_SIZE \
  --lr $LR \
  --num-tasks $NUM_TASKS \
  --domainnet-path "$DOMAINNET_META" \
  --domainnet-image-base-path "$DOMAINNET_IMAGES" \
  --output-dir "./outputs/domainnet_finetuning"

# 2. EWC (Elastic Weight Consolidation)
python main_domainnet.py \
  --gpu $GPU --seed $SEED \
  --approach ewc \
  --network resnet18 \
  --nepochs $NEPOCHS \
  --batch-size $BATCH_SIZE \
  --lr $LR \
  --num-tasks $NUM_TASKS \
  --domainnet-path "$DOMAINNET_META" \
  --domainnet-image-base-path "$DOMAINNET_IMAGES" \
  --output-dir "./outputs/domainnet_ewc" \
  --lamb 5000  # EWC lambda参数

# 3. LwF (Learning without Forgetting)
python main_domainnet.py \
  --gpu $GPU --seed $SEED \
  --approach lwf \
  --network resnet18 \
  --nepochs $NEPOCHS \
  --batch-size $BATCH_SIZE \
  --lr $LR \
  --num-tasks $NUM_TASKS \
  --domainnet-path "$DOMAINNET_META" \
  --domainnet-image-base-path "$DOMAINNET_IMAGES" \
  --output-dir "./outputs/domainnet_lwf" \
  --lamb 1  # LwF lambda参数

# ============ Semantic方法实验 ============

# 4. Semantic CE
python main_domainnet.py \
  --gpu $GPU --seed $SEED \
  --approach semantic_ce \
  --network resnet18 \
  --nepochs $NEPOCHS \
  --batch-size $BATCH_SIZE \
  --lr $LR \
  --num-tasks $NUM_TASKS \
  --domainnet-path "$DOMAINNET_META" \
  --domainnet-image-base-path "$DOMAINNET_IMAGES" \
  --output-dir "./outputs/domainnet_semantic_ce"

# 5. Semantic Proto Replay
python main_domainnet.py \
  --gpu $GPU --seed $SEED \
  --approach semantic_proto_replay \
  --network resnet18 \
  --nepochs $NEPOCHS \
  --batch-size $BATCH_SIZE \
  --lr $LR \
  --num-tasks $NUM_TASKS \
  --domainnet-path "$DOMAINNET_META" \
  --domainnet-image-base-path "$DOMAINNET_IMAGES" \
  --output-dir "./outputs/domainnet_semantic_proto_replay"

# ============ 提出的方法 ============

# 6. My Method (你的主要方法)
python main_domainnet.py \
  --gpu $GPU --seed $SEED \
  --approach my_method \
  --network resnet18 \
  --nepochs $NEPOCHS \
  --batch-size $BATCH_SIZE \
  --lr $LR \
  --num-tasks $NUM_TASKS \
  --domainnet-path "$DOMAINNET_META" \
  --domainnet-image-base-path "$DOMAINNET_IMAGES" \
  --output-dir "./outputs/domainnet_my_method"

echo "所有实验完成！"
