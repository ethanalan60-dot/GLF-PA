# Software, weights and imagery

| Component | Origin and conditions | Included files |
|---|---|---|
| GLF-PA v1.0.1 | The public GLF-PA project distributes its software under GNU GPL v3. | The original license is in `src/GLF-PA_v1.0.1/LICENSE`. The decoder and encoder integration retain their original sources. |
| DINOv3 ViT-L/16 | Meta DINOv3 License. Weight distribution used in the work is `timm/vit_large_patch16_dinov3.lvd1689m`, pinned at `30c1109559f65dea34316b0d4842d35c5771fe11`. | Original license, model card, configuration and SHA-256 manifest are under `src/GLF-PA_v1.0.1/models`. Users obtain the large weight file from its original source. |
| AnyUp | Wimmer and coauthors. Upstream code at `351807a9c4287368732cc247f26c7c81c9139af4`, distributed under CC BY 4.0. AnyUp authorship and upstream documentation are retained in its directory. | `src/Enhanced/upstream_anyup` contains the original license, code, release URL and 3,541,624-byte multi-backbone weight. SHA-256 is `b6cc407da8986c7e5c9098e61f7531767a9aca8fff20a1bc6c99d488e61aac59`. |
| Domestic UAV data | Ten-species GLF-PA domestic dataset, CC BY 4.0, original attribution retained. | Four support images and paired masks for training verification, and the original inference example. |
| WeedsGalore and EWIS1 | Celikkan and coauthors, WeedsGalore. Genze, Grieb and Grimm, EWIS1 v1. Published examples are credited in their figure captions under CC BY 4.0. | This release contains a WeedsGalore example and masks with derived statistics, attributed to Celikkan, Kunzmann, Yeskaliyev, Itzerott, Klein and Herold. The EWIS1 material included here consists of derived statistics. The derived maize weed-union masks merge the study classes. See the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). |
| WeedMap | Sa and coauthors. ETH data distribution specifies noncommercial use. | This package distributes derived numerical summaries. Obtain original images from the dataset provider under its terms. |
| Natural Earth | Natural Earth 1:50m public-domain cartographic outlines. | Fig. 1 uses the land outline behind the study's survey positions. |

Original MorphoGLF software is supplied under the repository’s GNU GPL v3 license. The authors’ numeric results and PlantPatch-10 examples are available under CC BY 4.0. External datasets, pretrained weights and upstream software retain their respective attribution and license notices.

[GLF-PA software](https://github.com/ethanalan60-dot/GLF-PA/releases/tag/v1.0.1) · [Domestic data](https://github.com/ethanalan60-dot/GLF-PA/releases/tag/dataset-v1.0) · [DINOv3 model](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m/tree/30c1109559f65dea34316b0d4842d35c5771fe11) · [AnyUp source](https://github.com/wimmerth/anyup/tree/351807a9c4287368732cc247f26c7c81c9139af4)

[WeedsGalore](https://github.com/GFZ/weedsgalore) · [EWIS1 v1](https://doi.org/10.17632/6j5pxgf437.1) · [WeedMap](https://doi.org/10.3929/ethz-c-000788571) · [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/)
