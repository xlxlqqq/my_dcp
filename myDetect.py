#!/usr/bin/env python
# -*- coding: utf-8 -*-


from __future__ import print_function
import os
import gc
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
from data import ModelNet40
from model import DCP
from util import transform_point_cloud, npmat2euler
import numpy as np
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from tqdm import tqdm
import time

import shutil

class IOStream:
    def __init__(self, path):
        self.f = open(path, 'a')

    def cprint(self, text):
        print(text)
        self.f.write(text + '\n')
        self.f.flush()

    def close(self):
        self.f.close()


def _init_(args):
    if not os.path.exists('checkpoints'):
        os.makedirs('checkpoints')
    if not os.path.exists('checkpoints/' + args.exp_name):
        os.makedirs('checkpoints/' + args.exp_name)
    if not os.path.exists('checkpoints/' + args.exp_name + '/' + 'models'):
        os.makedirs('checkpoints/' + args.exp_name + '/' + 'models')

    destination_dir = os.path.join('checkpoints', args.exp_name)
    os.makedirs(destination_dir, exist_ok=True)

    shutil.copy('main.py', os.path.join(destination_dir, 'main.py.backup'))
    shutil.copy('model.py', os.path.join(destination_dir, 'model.py.backup'))
    shutil.copy('data.py', os.path.join(destination_dir, 'data.py.backup'))

# 读取txt点云
def loadPointCloudSpace(path):
    pointCloud = np.loadtxt(path, delimiter = ' ', usecols=(0, 1, 2))
    pointCloud = torch.from_numpy(pointCloud)
    return pointCloud

def loadModel(args, modelPath):
    net = DCP(args).cuda()
    net.load_state_dict(torch.load(modelPath), strict=False)
    return net

def testOneSave(source, target):
    return


def main():
    parser = argparse.ArgumentParser(description='Point Cloud Registration')
    parser.add_argument('--exp_name', type=str, default='exp', metavar='N',
                        help='Name of the experiment')
    parser.add_argument('--model', type=str, default='dcp', metavar='N',
                        choices=['dcp'],
                        help='Model to use, [dcp]')
    parser.add_argument('--emb_nn', type=str, default='pointnet', metavar='N',
                        choices=['pointnet', 'dgcnn'],
                        help='Embedding nn to use, [pointnet, dgcnn]')
    parser.add_argument('--pointer', type=str, default='identity', metavar='N',
                        choices=['identity', 'transformer'],
                        help='Attention-based pointer generator to use, [identity, transformer]')
    parser.add_argument('--head', type=str, default='svd', metavar='N',
                        choices=['mlp', 'svd', ],
                        help='Head to use, [mlp, svd]')
    parser.add_argument('--emb_dims', type=int, default=512, metavar='N',
                        help='Dimension of embeddings')
    parser.add_argument('--n_blocks', type=int, default=1, metavar='N',
                        help='Num of blocks of encoder&decoder')
    parser.add_argument('--n_heads', type=int, default=4, metavar='N',
                        help='Num of heads in multiheadedattention')
    parser.add_argument('--ff_dims', type=int, default=1024, metavar='N',
                        help='Num of dimensions of fc in transformer')
    parser.add_argument('--dropout', type=float, default=0.0, metavar='N',
                        help='Dropout ratio in transformer')
    parser.add_argument('--batch_size', type=int, default=1, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--test_batch_size', type=int, default=10, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--epochs', type=int, default=300, metavar='N',
                        help='number of episode to train ')
    parser.add_argument('--use_sgd', action='store_true', default=False,
                        help='Use SGD')
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.001, 0.1 if using sgd)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False,
                        help='enables CUDA training')
    parser.add_argument('--seed', type=int, default=1234, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--eval', action='store_true', default=True,
                        help='evaluate the model')
    parser.add_argument('--cycle', type=bool, default=False, metavar='N',
                        help='Whether to use cycle consistency')
    parser.add_argument('--gaussian_noise', type=bool, default=False, metavar='N',
                        help='Wheter to add gaussian noise')
    parser.add_argument('--unseen', type=bool, default=False, metavar='N',
                        help='Wheter to test on unseen category')
    parser.add_argument('--num_points', type=int, default=1024, metavar='N',
                        help='Num of points to use')
    parser.add_argument('--dataset', type=str, default='modelnet40', choices=['modelnet40'], metavar='N',
                        help='dataset to use')
    parser.add_argument('--factor', type=float, default=4, metavar='N',
                        help='Divided factor for rotations')
    parser.add_argument('--model_path', type=str, default='', metavar='N',
                        help='Pretrained model path')

    sourcePath = "./data/mytest/stud/source.txt"
    targetPath = "./data/mytest/stud/target.txt"

    source = loadPointCloudSpace(sourcePath)
    target = loadPointCloudSpace(targetPath)


    source = source.cuda()
    target = target.cuda()
    source = source.unsqueeze(0).permute(0, 2, 1).float()
    target = target.unsqueeze(0).permute(0, 2, 1).float()

    print(source.type())

    args = parser.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    _init_(args)

    textio = IOStream('checkpoints/' + args.exp_name + '/run.log')
    textio.cprint(str(args))

    net = DCP(args).cuda()
    modelPath = "./checkpoints/exp/models/model.best.t7"
    model = torch.load(modelPath)
    net.load_state_dict(model, strict=False)
    net.eval()

    start_time = time.time()
    testOneSave(source, target)
    rotation_ab_pred, translation_ab_pred, rotation_ba_pred, translation_ba_pred = net(source, target)

    end_time = time.time()
    process_time = end_time - start_time

    print(process_time)

    transformation_matrix = torch.zeros(4, 4)
    transformation_matrix[:3, :3] = rotation_ab_pred
    transformation_matrix[:3, 3] = translation_ab_pred.squeeze()
    transformation_matrix[3, 3] = 1
    print(transformation_matrix)

    transNP = transformation_matrix.detach().numpy()

    for i in range(4):
        print(transNP[i][0], transNP[i][1], transNP[i][2], transNP[i][3])


if __name__ == "__main__":
    main()