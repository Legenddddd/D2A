<div align="center">

# Attraction Diminishing and Distributing for Few-Shot Class-Incremental Learning

Li-Jun Zhao, Zhen-Duo Chen, Yongxin Wang, Xin Luo, and Xin-Shun Xu

**CVPR 2025**

[![Paper](https://img.shields.io/badge/Paper-2F6FEB?style=for-the-badge&logo=readthedocs&logoColor=white)](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_Attraction_Diminishing_and_Distributing_for_Few-Shot_Class-Incremental_Learning_CVPR_2025_paper.pdf)

</div>

## 📚 Citation

```bibtex
@inproceedings{zhao2025attraction,
  title={Attraction Diminishing and Distributing for Few-Shot Class-Incremental Learning},
  author={Zhao, Li-Jun and Chen, Zhen-Duo and Wang, Yongxin and Luo, Xin and Xu, Xin-Shun},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={25657--25666},
  year={2025}
}
```

[DOI](https://doi.org/10.1109/CVPR52734.2025.02389)

## 🛠️ Requirements

- Python 3.8
- [PyTorch and torchvision](https://pytorch.org/) with CUDA support
- NumPy, scikit-learn, Pillow, and tqdm

Install a matching PyTorch and torchvision build for your CUDA environment, and install the remaining dependencies.

```bash
pip install -r requirements.txt
```

## 📦 Data Preparation

The source code supports three benchmark datasets, namely miniImageNet, CIFAR100, and CUB200. We follow the [CEC](https://github.com/icoz69/CEC-CVPR2021) setting and use the same session index lists for training.

Clone CEC and copy its index lists into the data directory.

```bash
git clone https://github.com/icoz69/CEC-CVPR2021.git
mkdir -p data
cp -r CEC-CVPR2021/data/index_list data/
```

CIFAR100 is downloaded automatically. For miniImageNet and CUB200, download the datasets from [here](https://drive.google.com/drive/folders/11LxZCQj2FRCs0JTsf_dafvTHqFn2yGSN?usp=sharing) and extract them under `data/`. The expected structure is as follows.

```text
data/
├── index_list/
│   ├── cifar100/
│   ├── cub200/
│   └── mini_imagenet/
├── cifar-100-python/
├── CUB_200_2011/
│   ├── images/
│   ├── images.txt
│   ├── image_class_labels.txt
│   └── train_test_split.txt
└── miniimagenet/
    ├── images/
    └── split/
        ├── train.csv
        └── test.csv
```

Use `-dataroot` to specify a different data directory if needed. For CUB200, ImageNet-pretrained ResNet-18 weights are automatically downloaded to `checkpoints/` on the first run.

## 🚀 Training and Evaluation

Run the following commands from the repository root to train and evaluate D2A with the supplied hyperparameters.

### 🧪 miniImageNet

```bash
python train.py -project base -dataset mini_imagenet -dataroot ./data/ -base_mode ft_cos -new_mode avg_cos -gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 100 -schedule Milestone -milestones 40 70 -gpu 0 -temperature 16 -m 0.3
```

### 🧪 CIFAR100

```bash
python train.py -project base -dataset cifar100 -dataroot ./data/ -base_mode ft_cos -new_mode avg_cos -gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 100 -schedule Milestone -milestones 60 70 -gpu 0 -temperature 16 -m 0.1
```

### 🧪 CUB200

```bash
python train.py -project base -dataset cub200 -dataroot ./data/ -base_mode ft_cos -new_mode avg_cos -gamma 0.1 -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -epochs_base 100 -schedule Milestone -milestones 30 40 60 80 -gpu 0 -temperature 16 -m 0.3
```

The training script runs the base session and subsequent incremental sessions. The mixed-metric D2A results for incremental sessions are printed by `test_t` in `models/base/fscil_trainer.py`. The original trainer also records cosine-classifier scores in `checkpoint/`; use the mixed-metric output when evaluating Diminishing Attraction.

## 🙏 Acknowledgment

Our project references the code in the following repository.

- [CEC](https://github.com/icoz69/CEC-CVPR2021)
