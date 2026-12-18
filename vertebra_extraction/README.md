# Domain-adapted vertebra extraction

**[HRNet-W48 generator](models/hrnet/extraction_hrnet.py)** · **[Domain discriminator and GRL](models/domain_adaptation.py)** · **[Extraction loss](models/losses/extraction_loss.py)**

- `build_extraction_network()` takes a grayscale tensor `[B, 1, 512, 512]` and produces sigmoid intensity maps `[B, 5, 512, 512]` in L1–L5 order. HRNet provides four resolutions. The decoder maps each stream to 256 channels, then progressively upsamples and adds it to the next finer stream. Two transposed-convolution blocks (256 → 128 → 64) feed a final 3 × 3 convolution and sigmoid.
- `return_features=True` also returns the fused 256-channel map at one-quarter resolution. `GradientReversal.apply(features, coefficient)` multiplies feature gradients by `-coefficient`. `gradient_reversal_coefficient(progress)` implements the Methods schedule for progress in [0, 1].
- `FeatureDomainDiscriminator` uses two stride-2 convolution blocks (256 → 256 → 128), LeakyReLU, global average pooling, and a two-class classifier. The convolution and linear weights use spectral normalization as in the reference implementation. `domain_ce_loss` averages source (0) and target (1) cross-entropy with equal domain weight.
- `compute_extraction_loss` uses source predictions and targets in [0, 1]. It combines per-channel NCC, intensity MSE, and grayscale soft Dice with weights 60, 15000 and 20, respectively. Dice uses squared intensities in its denominator.

The HRNet files remain under the MIT License, including local modifications in those files. `gradient_reversal_coefficient` is the domain-adversarial schedule of Ganin et al., JMLR 2016; the manuscript uses that schedule and does not originate it. Weights and schedules on this page are the reported method settings. See the repository [third-party notices](../THIRD_PARTY_NOTICES.md).

