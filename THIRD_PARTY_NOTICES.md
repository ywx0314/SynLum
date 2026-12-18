# Third-party notices

This file is the attribution record for the release. A source header and this notice should be read together. Neither one narrows an upstream license. The [research-only license](LICENSE) applies only to material for which the releasing author can grant that permission. It does not replace MIT or Apache License 2.0 terms that independently cover an upstream expression, including when that expression sits in the same file as a project addition.

The notices below identify published methods and public implementations that the local code follows. They do not assert that every line was copied, and they do not assert that any module was written independently of those works.

## Microsoft HRNet

`vertebra_extraction/models/hrnet/extraction_hrnet.py` and `vertebra_extraction/models/hrnet/hrnet_config.py` derive from Microsoft HRNet. Their original copyright and author notices remain in the files.

- Paper: Ke Sun, Bin Xiao, Dong Liu, and Jingdong Wang. Deep High-Resolution Representation Learning for Human Pose Estimation. CVPR 2019.
- Upstream repository: [HRNet Semantic Segmentation](https://github.com/HRNet/HRNet-Semantic-Segmentation).
- License: MIT License. The text shipped with this release is [LICENSES/HRNet-MIT.txt](LICENSES/HRNet-MIT.txt). The upstream license page is [HRNet-OCR/LICENSE](https://github.com/HRNet/HRNet-Semantic-Segmentation/blob/HRNet-OCR/LICENSE).

Modifications in these two files, including the extraction head and normalization changes, are released under the same MIT License. The research-only license does not apply to these two files. This avoids attaching a noncommercial restriction to Microsoft's MIT code or to edits that are not maintained as separate files.

The upstream repository identifies a BSD license for its `syncbn` component. That component is not included here.

## DAGNet

The biplanar image encoder in `template_nlf/models/image_encoder.py`, `template_nlf/models/biplanar_encoder.py`, and `template_nlf/models/cross_view/` corresponds to DAGNet. Checkpoint attributes `fdim`, `cfe2`, `cfe3`, `cfe4`, and `cgfm` are retained so existing checkpoints still load. `pos_encoder_ol` and `pos_encoder_sd` retain DAGNet's names for its vertical and horizontal views. In this project the two inputs are an AP radiograph and a lateral radiograph.

- Paper: Shilong Hong, Yanzhou Zhou, and Weichao Xu. DAGNet: A Dual-View Attention-Guided Network for Efficient X-ray Security Inspection. 2025 International Joint Conference on Neural Networks (IJCNN), 2025. DOI: [10.1109/ijcnn64981.2025.11227990](https://doi.org/10.1109/ijcnn64981.2025.11227990). arXiv:[2502.01710](https://arxiv.org/abs/2502.01710).
- Code repository named by the paper: [https://github.com/ShilongHong/DAGNet](https://github.com/ShilongHong/DAGNet).

The arXiv record displays a CC BY-NC-ND 4.0 license for the manuscript. That manuscript license is separate from any license on the code. A README associated with the code states that the code is under the MIT License; a LICENSE file was not retrieved from `https://raw.githubusercontent.com/hong-shilong/ijcnn2025/main/LICENSE` when these notices were written. Confirm the current upstream code license before redistributing material taken from that repository. This release does not vendor the DAGNet repository.

The research-only license does not claim ownership of DAGNet and does not narrow any permission DAGNet's authors grant for their own code.

## DFFormer dynamic filter and MetaFormer StarReLU

`StarReLU`, `Mlp`, and `DynamicFilterV2` in `template_nlf/models/cross_view/fcem.py` follow the FFT dynamic filter and its StarReLU activation.

- Dynamic filter: Yuki Tatsunami and Masato Taki, AAAI 2024. DOI: [10.1609/aaai.v38i14.29457](https://doi.org/10.1609/aaai.v38i14.29457). Code: [okojoalg/dfformer](https://github.com/okojoalg/dfformer), MIT License, Copyright (c) 2023 Yuki Tatsunami. Text: [LICENSES/DFFormer-MIT.txt](LICENSES/DFFormer-MIT.txt).
- StarReLU: Weihao Yu et al., MetaFormer Baselines for Vision, arXiv:[2210.13452](https://arxiv.org/abs/2210.13452). Repository [sail-sg/metaformer](https://github.com/sail-sg/metaformer), Apache License 2.0. Text: [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

`DynamicFilterV2` takes two feature maps and adds a cross-view gating linear layer. Those are local changes. They do not replace the MIT License for the dynamic-filter expression or the Apache License 2.0 for the StarReLU expression. DAGNet's FDIM is itself described as inspired by Tatsunami et al.; citing both DAGNet and DFFormer is intentional.

## CBAM

`template_nlf/models/cross_view/cbam.py` is a shortened channel-then-spatial attention module following:

- Sanghyun Woo, Jongchan Park, Joon-Young Lee, and In So Kweon. CBAM: Convolutional Block Attention Module. ECCV 2018, pp. 3–19.
- Reference implementation by Jongchan Park, [attention-module](https://github.com/Jongchan/attention-module), MIT License, Copyright (c) 2019 Jongchan Park. Text: [LICENSES/CBAM-MIT.txt](LICENSES/CBAM-MIT.txt).

The shortened file, including its adaptations, is released under that MIT License. The research-only license does not apply to it.

## RT-DETR helpers

The activation helper and `ConvNormLayer` follow RT-DETR.

- Paper: Yian Zhao, Wenyu Lv, Shangliang Xu, Jinman Wei, Guanzhong Wang, Qingqing Dang, Yi Liu, and Jie Chen. DETRs Beat YOLOs on Real-time Object Detection. CVPR 2024. The same citation is in [CITATION.md](CITATION.md).
- Code: [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR), Apache License 2.0, Copyright (c) 2023 lyuwenyu.
- Local files: `template_nlf/models/cross_view/activations.py` and `convolution.py`. `CSPRepLayer` in `cafm.py` follows the RT-DETR constructor and changes the bottleneck.

The parameter name `inpace` is the upstream spelling and is retained. Adaptations in the helper files are also under Apache License 2.0. Text: [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). The research-only license does not narrow that grant.

## Domain-adversarial gradient reversal

`vertebra_extraction/models/domain_adaptation.py` implements the gradient-reversal layer and the schedule `2 / (1 + exp(-10 * progress)) - 1` from domain-adversarial training:

> Yaroslav Ganin et al. Domain-Adversarial Training of Neural Networks. *Journal of Machine Learning Research*, 17(59):1–35, 2016.

The file is a short local implementation of that published schedule. It does not include a third-party source file. The manuscript's extraction method uses this schedule; the schedule itself is not original to the manuscript.

## Project materials and separately installed packages

Code for which the releasing author grants the [research-only license](LICENSE) is Copyright (c) 2026 Wanxin Yu (yuwanxin@sjtu.edu.cn). The citation requirements in [CITATION.md](CITATION.md) apply to those materials. They do not replace, revoke, or restrict the MIT and Apache permissions named above.

PyTorch supports the model code. NumPy and SciPy support the optional template-mesh spectral helper. Each package is installed separately and remains under its own license. This repository does not distribute those packages.
