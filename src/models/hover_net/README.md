
# HoVer-Net as an histo-miner submodule

Here is the presentation of SCC Hovernet model, as a submodule of histo-miner. The original code is coming from: [hover-ner repository](https://github.com/vqdang/hover_net).
This fork contains some variation corresponding to the specific training used for histo-miner pipeline. 


## Presentation of SCC Hovernet

A multiple branch network that performs nuclear instance segmentation and classification within a single network. The network leverages the horizontal and vertical distances of nuclear pixels to their centres of mass to separate clustered cells. A dedicated up-sampling branch is used to classify the nuclear type for each segmented instance.  <br />


## Installation from yml file

One can install the required dependencies inside a conda env as follow:

**Step 1.** Open a terminal in your local or remote device, create hovernet_submodule environment using the corresponding yml congif and activate it: 
```shell
conda env create -f hovernet_submodule.yml 
conda activate hovernet_submodule
```

**Step 2.** Install PyTorch ([official instructions](https://pytorch.org/get-started/locally/)):

- **Recommended:** install PyTorch version 1.10 with CUDA 11.3 (tested on V100 and A100 GPUs):
```shell
pip install torch==1.10.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

- **Not Recommended:** Original env from [hovernet repository](https://github.com/vqdang/hover_net), install  PyTorch version 1.6 with CUDA 10.2 (not working on A100 and younger):
```shell
pip install torch==1.6.0 torchvision==0.7.0
```


## Installation from scratch

Alternatively the hovernet_submodule env can be installed from python and conda requirements as follows:

**Step 1.** Open a terminal in your local or remote device, create a conda environment and activate it: 

```shell
conda create -n hovernet_submodule python==3.6.12 -y
conda activate hovernet_submodule
```

**Step 2.** Install PyTorch ([official instructions](https://pytorch.org/get-started/locally/)):

- **Recommended:** install PyTorch version 1.10 with CUDA 11.3 (tested on V100 and A100 GPUs):
```shell
pip install torch==1.10.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

- **Not Recommended:** Original env from [hovernet repository](https://github.com/vqdang/hover_net), install  PyTorch version 1.6 with CUDA 10.2 (not working on A100 and younger):
```shell
pip install torch==1.6.0 torchvision==0.7.0
```

**Step 3**. Install conda dependancies:
```shell
chmod +x setup_condainstall.sh
./setup_condainstall.sh
```

**Step 4**. Install python dependancies. Still inside the `hovernet_submodule` env run:

```shell
pip install -r requirements.txt
```





