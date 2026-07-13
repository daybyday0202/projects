#!/usr/bin/env python3
"""
DomainNet 跨域类增量学习实验入口

支持方法: Finetuning, LwF, EWC, iCaRL
网络: ResNet18, ResNet50 等

使用方法:
    python src/train.py --approach finetuning --nepochs 100
    python src/train.py --approach lwf --nepochs 100
    python src/train.py --approach my_method --nepochs 100
"""

import os
import sys
import time
import json
import torch
import argparse
import importlib
import numpy as np

import utils
import approach
from datasets.dataset_config import dataset_config
from networks import tvmodels, allmodels, set_tvmodel_head_var
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sn
from matplotlib import pyplot


def plot_confusion(df_cm, save_dir='heat_map_show.pdf', labels=None, cmap='YlGnBu', name='Acc for each task'):
    """绘制混淆矩阵/准确率热力图"""
    print(f"保存结果到: {save_dir}")
    fig = pyplot.figure(figsize=(15.5, 15))
    sn.set(font_scale=2.0)
    mask = np.zeros_like(df_cm)
    mask[np.triu_indices_from(mask)] = True
    for i in range(mask.shape[0]):
        mask[i][i] = 0
    with sn.axes_style("white"):
        # 生成任务标签
        task_labels = [f'Task {i}' for i in range(df_cm.shape[0])]
        hm = sn.heatmap(
            df_cm, annot=True, xticklabels=task_labels, yticklabels=task_labels,
            mask=mask, vmin=0, vmax=1, fmt=".2%", annot_kws={"size": 20},
            cmap=cmap, cbar_kws={'label': name}
        )
    hm.yaxis.set_ticklabels(hm.yaxis.get_ticklabels(), rotation=0, ha='right', fontsize=24)
    hm.xaxis.set_ticklabels(hm.xaxis.get_ticklabels(), rotation=45, ha='right', fontsize=24)
    hm.xaxis.set_label('Task (Tested)')
    hm.yaxis.set_label('Task (Trained)')
    fig.savefig(save_dir, format='pdf', dpi=300, bbox_inches='tight', pad_inches=0.1)
    matplotlib.rc_file_defaults()
    plt.close()


def save_results(acc_taw, acc_tag, forg_taw, forg_tag, taskcla, output_dir, metric1_name='taw', metric2_name='tag'):
    """保存实验结果到JSON文件"""
    results = {
        'acc_taw': acc_taw.tolist(),
        'acc_tag': acc_tag.tolist(),
        'forg_taw': forg_taw.tolist(),
        'forg_tag': forg_tag.tolist(),
        'metric1_name': metric1_name,
        'metric2_name': metric2_name,
        'taskcla': taskcla,
        'summary': {
            'avg_acc_taw': float(acc_taw[-1].mean()),
            'avg_acc_tag': float(acc_tag[-1].mean()),
            'avg_forg_taw': float(forg_taw[-1].mean()),
            'avg_forg_tag': float(forg_tag[-1].mean()),
            f'avg_acc_{metric1_name}': float(acc_taw[-1].mean()),
            f'avg_acc_{metric2_name}': float(acc_tag[-1].mean()),
            f'avg_forg_{metric1_name}': float(forg_taw[-1].mean()),
            f'avg_forg_{metric2_name}': float(forg_tag[-1].mean()),
        }
    }

    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"结果已保存到: {results_path}")

    return results


def main(argv=None):
    tstart = time.time()

    # ============ 命令行参数解析 ============
    parser = argparse.ArgumentParser(description='DomainNet Cross-Domain Class Incremental Learning')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--datasets', default=['domainnet'], type=str, nargs='+',
                       choices=list(dataset_config.keys()), metavar="DATASET")
    parser.add_argument('--num-workers', default=4, type=int, help='Number of data loading workers')
    parser.add_argument('--pin-memory', default=False, type=bool, help='Pin memory for DataLoader')
    parser.add_argument('--batch-size', default=64, type=int, help='Batch size')
    parser.add_argument('--num-tasks', default=10, type=int, help='Number of tasks (default: 10 for DomainNet)')
    parser.add_argument('--network', default='resnet18', type=str, choices=allmodels, metavar="NETWORK")
    parser.add_argument('--keep-existing-head', action='store_true', help='Keep existing classification head')
    parser.add_argument('--pretrained', action='store_true', help='Use pretrained weights')
    parser.add_argument('--approach', default='finetuning', type=str, choices=approach.__all__, metavar="APPROACH")
    parser.add_argument('--nepochs', default=100, type=int, help='Number of epochs per task')
    parser.add_argument('--lr', default=0.05, type=float, help='Initial learning rate')
    parser.add_argument('--lr-min', default=1e-4, type=float, help='Minimum learning rate')
    parser.add_argument('--lr-factor', default=3, type=float, help='Learning rate decay factor')
    parser.add_argument('--lr-patience', default=5, type=int, help='Patience for LR scheduler')
    parser.add_argument('--clipping', default=10000, type=float, help='Gradient clipping value')
    parser.add_argument('--momentum', default=0.0, type=float, help='Momentum')
    parser.add_argument('--weight-decay', default=0.0, type=float, help='Weight decay')
    parser.add_argument('--warmup-nepochs', default=0, type=int, help='Warmup epochs')
    parser.add_argument('--warmup-lr-factor', default=1.0, type=float, help='Warmup LR factor')
    parser.add_argument('--multi-softmax', action='store_true', help='Use multi-head softmax')
    parser.add_argument('--fix-bn', action='store_true', help='Fix batch normalization')
    parser.add_argument('--output-dir', default=None, type=str,
                        help='Output directory (default: ./results/runs/<approach>)')
    parser.add_argument('--domainnet-path', default=None, type=str,
                        help='Override DomainNet metadata directory containing train/val/test/task_config files')
    parser.add_argument('--domainnet-image-base-path', default=None, type=str,
                        help='Override DomainNet image root directory')

    args, extra_args = parser.parse_known_args(argv)

    if args.domainnet_path is not None:
        dataset_config['domainnet']['path'] = os.path.abspath(args.domainnet_path)
    if args.domainnet_image_base_path is not None:
        dataset_config['domainnet']['image_base_path'] = os.path.abspath(args.domainnet_image_base_path)

    # ============ 基础参数设置 ============
    base_kwargs = dict(
        nepochs=args.nepochs, lr=args.lr, lr_min=args.lr_min, lr_factor=args.lr_factor,
        lr_patience=args.lr_patience, clipgrad=args.clipping, momentum=args.momentum,
        wd=args.weight_decay, multi_softmax=args.multi_softmax, wu_nepochs=args.warmup_nepochs,
        wu_lr_factor=args.warmup_lr_factor, fix_bn=args.fix_bn
    )

    # ============ 设置随机种子 ============
    utils.seed_everything(seed=args.seed)

    # ============ 设置设备 ============
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = 'cuda'
        print(f"使用 GPU: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = 'cpu'
        print("使用 CPU")

    # ============ 初始化网络 ============
    import importlib
    from networks.network import LLL_Net

    if args.network in tvmodels:
        tvnet = getattr(importlib.import_module(name='torchvision.models'), args.network)
        init_model = tvnet(pretrained=args.pretrained)
        set_tvmodel_head_var(init_model)
    else:
        net_module = getattr(importlib.import_module(name='networks'), args.network)
        init_model = net_module(pretrained=False)

    # ============ 初始化方法 ============
    from approach.incremental_learning import Inc_Learning_Appr
    Appr = getattr(importlib.import_module(name='approach.' + args.approach), 'Appr')
    appr_args, extra_args = Appr.extra_parser(extra_args)

    # ============ 样本管理（iCaRL需要） ============
    from datasets.exemplars_dataset import ExemplarsDataset
    Appr_ExemplarsDataset = Appr.exemplars_dataset_class()
    if Appr_ExemplarsDataset:
        appr_exemplars_dataset_args, extra_args = Appr_ExemplarsDataset.extra_parser(extra_args)
    else:
        appr_exemplars_dataset_args = argparse.Namespace()

    # ============ 加载数据 ============
    utils.seed_everything(seed=args.seed)
    from datasets.data_loader import get_loaders

    trn_loader, val_loader, tst_loader, taskcla = get_loaders(
        args.datasets, args.num_tasks, None, args.batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_memory
    )

    # ============ 初始化网络模型 ============
    utils.seed_everything(seed=args.seed)
    net = LLL_Net(init_model, remove_existing_head=not args.keep_existing_head)

    # ============ 获取数据集信息 ============
    first_train_ds = trn_loader[0].dataset
    transform = first_train_ds.transform
    class_indices = first_train_ds.class_indices

    # ============ 初始化方法实例 ============
    appr_kwargs = {**base_kwargs, **dict(**appr_args.__dict__)}
    if args.approach == 'my_method':
        # Use semantic class count (e.g., DomainNet=100), not expanded task head size.
        task_cfg = {}
        if args.datasets and args.datasets[0] == 'domainnet':
            task_cfg_path = os.path.join(dataset_config['domainnet']['path'], 'task_config.json')
            if os.path.exists(task_cfg_path):
                with open(task_cfg_path, 'r') as f:
                    task_cfg = json.load(f)

        semantic_ids = []
        for cfg in task_cfg.values():
            semantic_ids.extend(cfg.get('new_classes', []))
            semantic_ids.extend(cfg.get('style_classes', []) or [])
        c_total = (max(semantic_ids) + 1) if semantic_ids else None

        appr_kwargs['task_config'] = task_cfg
        if c_total is not None:
            appr_kwargs['c_total'] = c_total
    if Appr_ExemplarsDataset:
        appr_kwargs['exemplars_dataset'] = Appr_ExemplarsDataset(
            transform, class_indices, **appr_exemplars_dataset_args.__dict__
        )

    utils.seed_everything(seed=args.seed)
    appr = Appr(net, device, **appr_kwargs)

    # ============ 打印任务信息 ============
    print("\n" + "=" * 60)
    print("DomainNet 跨域类增量学习实验")
    print("=" * 60)
    print(f"方法: {args.approach}")
    print(f"网络: {args.network}")
    if args.datasets and args.datasets[0] == 'domainnet':
        print(f"DomainNet metadata: {dataset_config['domainnet']['path']}")
        print(f"DomainNet images: {dataset_config['domainnet']['image_base_path']}")
    print(f"任务数: {len(taskcla)}")
    print(f"每任务类别数: {[tc[1] for tc in taskcla]}")
    print(f"总类别数: {sum([tc[1] for tc in taskcla])}")
    print("=" * 60 + "\n")

    # ============ 创建输出目录并设置日志 ============
    if args.output_dir is None:
        args.output_dir = os.path.join('./results/runs', args.approach)
    args.output_dir = os.path.abspath(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    # 不使用 chdir，避免相对路径解析错误
    logger = utils.setup_logger(args.output_dir, 'training.log')
    
    print(f"日志已保存到: {os.path.abspath(os.path.join(args.output_dir, 'training.log'))}\n")

    # ============ 训练循环 ============
    max_task = len(taskcla)
    acc_taw = np.zeros((max_task, max_task))
    acc_metric2 = np.zeros((max_task, max_task))  # TAG for baselines, Proto for selected diagnostic methods
    forg_taw = np.zeros((max_task, max_task))
    forg_metric2 = np.zeros((max_task, max_task))
    is_my_method = (args.approach == 'my_method')
    is_proto_compare = (args.approach == 'semantic_ce_proto_compare')
    is_proto_replay = (args.approach in ['semantic_proto_replay', 'semantic_multi_proto_replay'])
    is_multi_proto_replay = (args.approach == 'semantic_multi_proto_replay')

    for t, (_, ncla) in enumerate(taskcla):
        if t >= max_task:
            continue

        print(f"\n{'=' * 60}")
        print(f"训练任务 {t} (共 {max_task} 个任务)")
        print(f"{'=' * 60}")

        # 添加新的分类头
        net.add_head(taskcla[t][1])
        net.to(device)

        # 训练当前任务
        appr.train(t, trn_loader[t], val_loader[t], val_loader[t])

        print('-' * 60)

        # 在所有已完成的任务上测试
        for u in range(t + 1):
            test_loss, acc_taw[t, u], acc_metric2[t, u] = appr.eval(u, tst_loader[u], tst_loader[u])

            # 计算遗忘率
            if u < t:
                forg_taw[t, u] = acc_taw[:t, u].max(0) - acc_taw[t, u]
                forg_metric2[t, u] = acc_metric2[:t, u].max(0) - acc_metric2[t, u]

            if is_my_method:
                print(f"  Task {u:2d}: Loss={test_loss:.3f} | "
                      f"Acc_ETF={100 * acc_taw[t, u]:5.1f}% | "
                      f"Acc_Proto={100 * acc_metric2[t, u]:5.1f}% | "
                      f"Forg_Proto={100 * forg_metric2[t, u]:5.1f}%")
            elif is_proto_compare:
                print(f"  Task {u:2d}: Loss={test_loss:.3f} | "
                      f"Acc_Center={100 * acc_taw[t, u]:5.1f}% | "
                      f"Acc_Micro={100 * acc_metric2[t, u]:5.1f}% | "
                      f"Forg_Micro={100 * forg_metric2[t, u]:5.1f}%")
            elif is_multi_proto_replay:
                print(f"  Task {u:2d}: Loss={test_loss:.3f} | "
                      f"Acc_MultiProto_TAW={100 * acc_taw[t, u]:5.1f}% | "
                      f"Acc_MultiProto_TAG={100 * acc_metric2[t, u]:5.1f}% | "
                      f"Forg_MultiProto_TAG={100 * forg_metric2[t, u]:5.1f}%")
            elif is_proto_replay:
                print(f"  Task {u:2d}: Loss={test_loss:.3f} | "
                      f"Acc_Proto_TAW={100 * acc_taw[t, u]:5.1f}% | "
                      f"Acc_Proto_TAG={100 * acc_metric2[t, u]:5.1f}% | "
                      f"Forg_Proto_TAG={100 * forg_metric2[t, u]:5.1f}%")
            else:
                print(f"  Task {u:2d}: Loss={test_loss:.3f} | "
                      f"Acc={100 * acc_metric2[t, u]:5.1f}% | "
                      f"Forg={100 * forg_metric2[t, u]:5.1f}%")

    # ============ 打印最终结果 ============
    print("\n" + "=" * 60)
    print("训练完毕 - 最终结果")
    print("=" * 60)

    if is_my_method:
        print("\n准确率矩阵 (ETF):")
        print(acc_taw)
        print("\n准确率矩阵 (Proto):")
        print(acc_metric2)
        print("\n遗忘率矩阵 (ETF):")
        print(forg_taw)
        print("\n遗忘率矩阵 (Proto):")
        print(forg_metric2)
    elif is_proto_compare:
        print("\n准确率矩阵 (Single-center Proto):")
        print(acc_taw)
        print("\n准确率矩阵 (Micro-cluster Proto):")
        print(acc_metric2)
        print("\n遗忘率矩阵 (Single-center Proto):")
        print(forg_taw)
        print("\n遗忘率矩阵 (Micro-cluster Proto):")
        print(forg_metric2)
    elif is_multi_proto_replay:
        print("\n准确率矩阵 (Multi-Proto TAW):")
        print(acc_taw)
        print("\n准确率矩阵 (Multi-Proto TAG):")
        print(acc_metric2)
        print("\n遗忘率矩阵 (Multi-Proto TAW):")
        print(forg_taw)
        print("\n遗忘率矩阵 (Multi-Proto TAG):")
        print(forg_metric2)
    elif is_proto_replay:
        print("\n准确率矩阵 (Proto TAW):")
        print(acc_taw)
        print("\n准确率矩阵 (Proto TAG):")
        print(acc_metric2)
        print("\n遗忘率矩阵 (Proto TAW):")
        print(forg_taw)
        print("\n遗忘率矩阵 (Proto TAG):")
        print(forg_metric2)
    else:
        print("\n准确率矩阵 (Task-Agnostic):")
        print(acc_metric2)
        print("\n遗忘率矩阵:")
        print(forg_metric2)

    # 计算平均指标
    final_acc_taw = acc_taw[-1].mean()
    final_acc_metric2 = acc_metric2[-1].mean()
    final_forg_taw = forg_taw[-1].mean()
    final_forg_metric2 = forg_metric2[-1].mean()

    print(f"\n最终平均指标:")
    if is_my_method:
        print(f"  Avg Acc (ETF): {final_acc_taw * 100:.2f}%")
        print(f"  Avg Acc (Proto): {final_acc_metric2 * 100:.2f}%")
        print(f"  Avg Forg (ETF): {final_forg_taw * 100:.2f}%")
        print(f"  Avg Forg (Proto): {final_forg_metric2 * 100:.2f}%")
    elif is_proto_compare:
        print(f"  Avg Acc (Single-center Proto): {final_acc_taw * 100:.2f}%")
        print(f"  Avg Acc (Micro-cluster Proto): {final_acc_metric2 * 100:.2f}%")
        print(f"  Avg Forg (Single-center Proto): {final_forg_taw * 100:.2f}%")
        print(f"  Avg Forg (Micro-cluster Proto): {final_forg_metric2 * 100:.2f}%")
    elif is_multi_proto_replay:
        print(f"  Avg Acc (Multi-Proto TAW): {final_acc_taw * 100:.2f}%")
        print(f"  Avg Acc (Multi-Proto TAG): {final_acc_metric2 * 100:.2f}%")
        print(f"  Avg Forg (Multi-Proto TAW): {final_forg_taw * 100:.2f}%")
        print(f"  Avg Forg (Multi-Proto TAG): {final_forg_metric2 * 100:.2f}%")
    elif is_proto_replay:
        print(f"  Avg Acc (Proto TAW): {final_acc_taw * 100:.2f}%")
        print(f"  Avg Acc (Proto TAG): {final_acc_metric2 * 100:.2f}%")
        print(f"  Avg Forg (Proto TAW): {final_forg_taw * 100:.2f}%")
        print(f"  Avg Forg (Proto TAG): {final_forg_metric2 * 100:.2f}%")
    else:
        print(f"  Avg Acc (TAW): {final_acc_taw * 100:.2f}%")
        print(f"  Avg Acc (TAG): {final_acc_metric2 * 100:.2f}%")
        print(f"  Avg Forg (TAW): {final_forg_taw * 100:.2f}%")
        print(f"  Avg Forg (TAG): {final_forg_metric2 * 100:.2f}%")

    # ============ 保存结果 ============
    if is_my_method:
        plot_confusion(acc_taw, save_dir=os.path.join(args.output_dir, 'heat_map_etf.pdf'),
                       cmap='YlGnBu', name='ETF Accuracy')
        plot_confusion(forg_taw, save_dir=os.path.join(args.output_dir, 'forg_etf.pdf'),
                       cmap='PuRd', name='ETF Forgetting')
        plot_confusion(acc_metric2, save_dir=os.path.join(args.output_dir, 'heat_map_proto.pdf'),
                       cmap='YlGnBu', name='Proto Accuracy')
        plot_confusion(forg_metric2, save_dir=os.path.join(args.output_dir, 'forg_proto.pdf'),
                       cmap='PuRd', name='Proto Forgetting')
    elif is_proto_compare:
        plot_confusion(acc_taw, save_dir=os.path.join(args.output_dir, 'heat_map_center_proto.pdf'),
                       cmap='YlGnBu', name='Single-center Proto Accuracy')
        plot_confusion(forg_taw, save_dir=os.path.join(args.output_dir, 'forg_center_proto.pdf'),
                       cmap='PuRd', name='Single-center Proto Forgetting')
        plot_confusion(acc_metric2, save_dir=os.path.join(args.output_dir, 'heat_map_micro_proto.pdf'),
                       cmap='YlGnBu', name='Micro-cluster Proto Accuracy')
        plot_confusion(forg_metric2, save_dir=os.path.join(args.output_dir, 'forg_micro_proto.pdf'),
                       cmap='PuRd', name='Micro-cluster Proto Forgetting')
    elif is_multi_proto_replay:
        plot_confusion(acc_taw, save_dir=os.path.join(args.output_dir, 'heat_map_multi_proto_taw.pdf'),
                       cmap='YlGnBu', name='Multi-Proto TAW Accuracy')
        plot_confusion(forg_taw, save_dir=os.path.join(args.output_dir, 'forg_multi_proto_taw.pdf'),
                       cmap='PuRd', name='Multi-Proto TAW Forgetting')
        plot_confusion(acc_metric2, save_dir=os.path.join(args.output_dir, 'heat_map_multi_proto_tag.pdf'),
                       cmap='YlGnBu', name='Multi-Proto TAG Accuracy')
        plot_confusion(forg_metric2, save_dir=os.path.join(args.output_dir, 'forg_multi_proto_tag.pdf'),
                       cmap='PuRd', name='Multi-Proto TAG Forgetting')
    elif is_proto_replay:
        plot_confusion(acc_taw, save_dir=os.path.join(args.output_dir, 'heat_map_proto_taw.pdf'),
                       cmap='YlGnBu', name='Proto TAW Accuracy')
        plot_confusion(forg_taw, save_dir=os.path.join(args.output_dir, 'forg_proto_taw.pdf'),
                       cmap='PuRd', name='Proto TAW Forgetting')
        plot_confusion(acc_metric2, save_dir=os.path.join(args.output_dir, 'heat_map_proto_tag.pdf'),
                       cmap='YlGnBu', name='Proto TAG Accuracy')
        plot_confusion(forg_metric2, save_dir=os.path.join(args.output_dir, 'forg_proto_tag.pdf'),
                       cmap='PuRd', name='Proto TAG Forgetting')
    else:
        plot_confusion(acc_metric2, save_dir=os.path.join(args.output_dir, 'heat_map_show.pdf'),
                       cmap='YlGnBu', name='Accuracy')
        plot_confusion(forg_metric2, save_dir=os.path.join(args.output_dir, 'forg.pdf'),
                       cmap='PuRd', name='Forgetting')

    if is_my_method:
        metric1_name, metric2_name = 'etf', 'proto'
    elif is_proto_compare:
        metric1_name, metric2_name = 'center_proto', 'micro_proto'
    elif is_multi_proto_replay:
        metric1_name, metric2_name = 'multi_proto_taw', 'multi_proto_tag'
    elif is_proto_replay:
        metric1_name, metric2_name = 'proto_taw', 'proto_tag'
    else:
        metric1_name, metric2_name = 'taw', 'tag'
    results = save_results(
        acc_taw, acc_metric2, forg_taw, forg_metric2, taskcla, args.output_dir,
        metric1_name=metric1_name, metric2_name=metric2_name,
    )

    # 保存配置信息
    config_info = {
        'approach': args.approach,
        'network': args.network,
        'num_tasks': args.num_tasks,
        'nepochs': args.nepochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'seed': args.seed,
        'datasets': args.datasets,
        'approach_args': dict(**appr_args.__dict__),
        'domainnet_path': dataset_config['domainnet']['path'] if 'domainnet' in args.datasets else None,
        'domainnet_image_base_path': dataset_config['domainnet'].get('image_base_path') if 'domainnet' in args.datasets else None,
    }
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config_info, f, indent=2)

    elapsed = time.time() - tstart
    print(f"\n总用时: {elapsed / 60:.2f} 分钟")
    print(f"结果保存在: {os.path.abspath(args.output_dir)}")

    return acc_taw, acc_metric2, forg_taw, forg_metric2


if __name__ == '__main__':
    main()
