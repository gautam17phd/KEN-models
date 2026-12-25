# KEN

<p align="center">
  <img src="docs/logo/ken_logo.png" alt="KEN: Convolutional Kernel-Embedded E(3)-Equivariant Networks" width="497">
</p>

KEN is a Convolutional Kernel-Embedded E(3)-Equivariant Networks (KEN) which takes Magnetic Interaction Tensors, Coulomb Matrix as convolution layers and uses E3 Graph neural networks, a combination of both CNN and GNN. 

# Data generation
execute generation.py in data folder.
input file: extended xyz format
ourput file: .pkl format 

# Python Environment Requirements
Execute the python container.sh file or use conda to install the required libraries.

# Training
Run run_train.sh file for tarining and edit the train.py file in the src folder to change the training settings. 
The checkpoints are saved in model folder so keep a folder named model in the run directory. 
The future updates will make the handling of training parameters easier with a config file. 
