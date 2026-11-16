# Python modules
import os, sys
import yaml
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader

# Own modules
with open('config.yml', 'r') as file:
    config = yaml.safe_load(file)
sys.path.append(config["project_dir"])
from CCRLDataset import CCRLDataset
from alpha_net import AlphaZeroNet
from xnor_cnn import XNORConv2d, XNORLinear
from resnet import *
# Training params
"""
You are suppose to change them from the config.yml file, not directly!
"""
num_epochs = config["num_epochs"]
num_blocks = config["num_blocks"]
num_filters = config["num_filters"]
num_workers = config["num_workers"]
batch_size = config["batch_size"]
ccrl_dir = config["dataset_dir"]
logmode = config["logmode"]
cuda = config["cuda"]
xnor = config["xnor_net"]
models_dir = config["models_dir"]
load_model = config["load_from_existing_model"]
model = config["model"]

# START TRAINING METHOD
def train():
    train_ds = CCRLDataset(ccrl_dir)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers = num_workers)
    if cuda:
        alphaZeroNet = AlphaZeroNet(num_blocks, num_filters).cuda()
    else:
        alphaZeroNet = AlphaZeroNet(num_blocks, num_filters)
    if load_model:
        alphaZeroNet.load_state_dict(torch.load(model, weights_only=True))    
    optimizer = optim.Adam(alphaZeroNet.parameters())
    print('Starting training')

    for epoch in range(num_epochs):
        alphaZeroNet.train()
        for iter_num, data in enumerate(train_loader):
            optimizer.zero_grad()
            if cuda:
                position = data['position'].cuda()
                valueTarget = data['value'].cuda()
                policyTarget = data['policy'].cuda()
            else:
                position = data['position']
                valueTarget = data['value']
                policyTarget = data['policy']

            # You can manually examine some the training data here
            valueLoss, policyLoss = alphaZeroNet(position, valueTarget = valueTarget,policyTarget = policyTarget)
            loss = valueLoss + policyLoss

            loss.backward()

            if xnor:
                for m in alphaZeroNet.modules():
                    if isinstance(m, XNORConv2d): 
                        m.update_gradient()
                    elif isinstance(m, XNORLinear):
                        m.update_gradient()
                    elif isinstance(m, ResidualBlock):
                        m.update_gradient()
            

            optimizer.step()
            message = 'Epoch {:03} | Step {:05} / {:05} | Value loss {:0.5f} | Policy loss {:0.5f}'.format(
                     epoch, iter_num, len(train_loader), float(valueLoss), float(policyLoss))
            
            if iter_num != 0 and not logmode:
                print(('\b' * len(message) ), end='')
            print(message, end='', flush=True)
            if logmode:
                print('')
        
        print('')
        networkFileName = 'model_{}x{}x{}.pt'.format(num_blocks, num_filters, num_epochs)
        torch.save(alphaZeroNet.state_dict(), models_dir + networkFileName)
        print('Saved model to {}'.format(networkFileName))

if __name__ == '__main__':
    train()