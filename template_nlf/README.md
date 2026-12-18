# Template neural localization field

[**Model**](models/template_nlf.py) · [**Cross-view encoder**](models/image_encoder.py) · [**Dynamic localization head**](models/localization_head.py) · [**Cone-beam geometry**](models/cone_beam_geometry.py) · [**Reconstruction loss**](models/reconstruction_losses.py)

1. A shared encoder processes AP and LAT images through stages of 64, 128, 256 and 512 channels. FCEM applies an adaptive frequency filter after Stage 1. DVCA adds positional encodings before multihead cross-attention after Stages 2–4. The Stage 4 DVCA outputs feed the two 2D localization branches directly. CAFM fuses those same outputs for the 3D localization branch.
2. The [spectral field](models/spectral_kernel_field.py) uses the first 1,024 nonconstant cotangent Laplace–Beltrami modes by default. It scales each eigenvector by 0.1 divided by the square root of its eigenvalue. A shared MLP produces one dynamic 1 × 1 kernel per vertex with 16 depth responses. The 2D branches sum the depth logits before spatial softmax. The 3D branch applies a joint softmax over depth, height and width. Both use heatmap expectations for coordinate decoding.
3. Calibrated rays from the two 2D predictions are triangulated. The relative 3D offsets are added to the triangulated centroid, then the resulting vertices are blended with the triangulated points. The 3D branch weight is drawn independently from a uniform distribution for each batch item in training mode and fixed at 0.5 in evaluation mode.

## Tensor interface

| Argument | Shape and convention |
|---|---|
| `eigenvalues`, `eigenvectors` | `[K+1]` and `[N, K+1]`, ordered by ascending eigenvalue with the constant mode first and rows in template vertex order |
| `image` | `[B, 2, H, H]`, AP then LAT, with a default side length of 512 pixels |
| `image_plane_vertices` | `[B, 2, 4, 3]` in mm, detector corners in top-left, bottom-left, bottom-right and top-right order |
| `light_source` | `[B, 2, 3]` in mm, one calibrated source per view |
| Model output | `[B, N, 3]` in mm and in the template vertex order |

The two camera tensors encode the calibrated cone-beam geometry in the reference implementation. Their view order and pixel coordinate systems must match the images. Template faces index the same vertex order. [Template mesh spectral encoding](spectral_encoding/compute_spectral_encoding.py) computes the cotangent stiffness matrix, lumped mass matrix and Laplace–Beltrami eigenpairs from template vertices and triangular faces.

The reconstruction objective combines dual-view reprojection and direct 3D supervision with the Charbonnier penalty `sqrt(mean(r²) + ε²) − ε`, where the mean is over the coordinates of each residual vector and ε is 0.02, together with first-layer kernel-MLP regularization (weight 0.01) and uniform mesh Laplacian coordinate regularization (weight 0.18). The Laplacian term compares predicted and ground-truth differential coordinates `δ_p = p − mean_{k ∈ N(p)} k` over the fixed template topology built via `build_mesh_topology_from_faces(faces)`. The 2D residual scale is 427 mm divided by image height.

The cotangent Laplace–Beltrami helper is a local implementation of the standard mesh discretization. It does not include a third-party geometry library.

## Training settings reported with the methods

The following are the reported optimization settings. 

Models were optimized with AdamW (β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸), an initial learning rate of 2.121 × 10⁻⁴, a batch size of 64, and 300 training epochs. The learning rate increased linearly during the first 2 epochs, decayed exponentially to approximately one-third of the initial rate during the main phase, and decayed exponentially from one-thirtieth to one-hundredth of the initial rate during the final 24 epochs.

## Provenance

The cross-view modules correspond to DAGNet (Hong, Zhou, and Xu, IJCNN 2025). The frequency-domain filter follows DFFormer, StarReLU follows MetaFormer, CBAM follows Woo et al., and the convolution helpers follow RT-DETR. Checkpoint attributes `fdim`, `cfe2`, `cfe3`, `cfe4`, and `cgfm` are retained for compatibility. `pos_encoder_ol` and `pos_encoder_sd` retain DAGNet's vertical and horizontal view names; here the inputs are AP and lateral radiographs. Licenses are in the repository [third-party notices](../THIRD_PARTY_NOTICES.md).
