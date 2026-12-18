# Lumbar Reconstruction

Core model code for an unpublished manuscript on lumbar surface reconstruction from biplanar radiographs. The two released stages are domain-adapted vertebra extraction and a template neural localization field.

This repository is a public research release of those definitions under a custom research-only license. Identified upstream code keeps its own license. It is not a medical device, it has not been cleared or approved for clinical use, and it is not for diagnosis, surgical planning, or treatment decisions. The manuscript title in [CITATION.md](CITATION.md) names the research topic. It is not an intended-use claim for this software.

| Component | Input | Output | Documentation |
|---|---|---|---|
| vertebra_extraction | One AP or lateral radiograph | Five grayscale vertebral images in L1–L5 order | [Extraction guide](vertebra_extraction/README.md) |
| template_nlf | Two images of one vertebra, its template spectral basis, and calibrated geometry | 3D coordinates in the original template vertex order | [Reconstruction guide](template_nlf/README.md) |

AP denotes anteroposterior. LAT and ML both refer to the lateral view. The reconstruction model uses one template and one model per lumbar level.

## Interactive demo

**[Explore the online demo ↗](https://ywx0314.github.io/lumbar-reconstruction/)** · [Reconstruction explorer](https://ywx0314.github.io/lumbar-reconstruction/#demo) · [Point mapping](https://ywx0314.github.io/lumbar-reconstruction/#mapping)

The demo illustrates the two-stage workflow from paired AP and lateral radiographs through vertebra extraction to L1–L5 surfaces in the template vertex order. Switch between original and extracted images, inspect calibrated projections, rotate the reconstruction, isolate individual lumbar levels, and overlay the CT reference.

[![Reconstruction explorer showing biplanar images, L1–L5 surfaces and a CT reference overlay](https://github.com/user-attachments/assets/befe8ba0-956f-4d8f-8690-368cfa757af3)](https://ywx0314.github.io/lumbar-reconstruction/#demo)

The point-mapping workspace uses the supplied L1–L5 statistical shape model templates as **Case 000**. Select a lumbar level and target case, then place surface or interior points on the template to explore their corresponding locations in the reconstruction. Linked cameras and matching point colors support side-by-side inspection; interior-point depth, shell opacity and coordinate readouts make the transfer visible. Interior points are transferred using mean value coordinates of the corresponding boundary.

[![Point-mapping workspace showing a template and reconstruction with a corresponding interior point](https://github.com/user-attachments/assets/79a7f160-96e7-461b-ac93-742aba5e6ccd)](https://ywx0314.github.io/lumbar-reconstruction/#mapping)

*Click either preview to open its interactive workspace.*

## Acknowledgments

The extraction backbone derives from Microsoft HRNet and remains available under the MIT License. Its gradient-reversal schedule follows domain-adversarial training (Ganin et al., 2016).

The biplanar encoder corresponds to DAGNet (Hong, Zhou, and Xu, IJCNN 2025; arXiv:2502.01710). The frequency-domain filter follows DFFormer (Tatsunami and Taki, AAAI 2024), and StarReLU follows MetaFormer (Yu et al., arXiv:2210.13452). CBAM follows Woo et al., ECCV 2018. Convolution helpers follow RT-DETR, Apache License 2.0.

Citations, file-level provenance, and the boundary between the research-only license and upstream licenses are in [CITATION.md](CITATION.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

Copyright (c) 2026 Wanxin Yu (yuwanxin@sjtu.edu.cn).

Project-owned code and modifications are available under the custom [Research-Only Noncommercial License](LICENSE): noncommercial scientific research only, with the citation requirement in [CITATION.md](CITATION.md) for publicly disseminated research results. Commercial use is not permitted under that license. Redistribution must preserve its conditions and the applicable notices. Citation is not permission for commercial use or for clinical use.

Microsoft HRNet, the CBAM module, the DFFormer dynamic filter, MetaFormer StarReLU, and the RT-DETR helpers keep the upstream licenses named in the [third-party notices](THIRD_PARTY_NOTICES.md). The research-only license does not narrow those grants.
