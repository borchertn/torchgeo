# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Mixins for dataset classes."""

from collections.abc import Sequence
from typing import Any, ClassVar

import matplotlib.pyplot as plt
import torch
from einops import rearrange
from matplotlib.colors import Colormap
from matplotlib.figure import Figure

from .errors import RGBBandsMissingError
from .utils import Sample, quantile_normalization


class PlottingMixin:
    """Mixin for dataset plotting.

    .. versionadded:: 0.10
    """

    #: Names of all available bands in the dataset.
    all_bands: ClassVar[tuple[str, ...]] = ()

    #: Names of RGB bands in the dataset.
    rgb_bands: ClassVar[tuple[str, ...]] = ()

    #: Subset of *all_bands* selected by user.
    bands: Sequence[str]

    #: Color map for the dataset
    cmap: str | Colormap | None = None

    #: Names of classes for classification and semantic segmentation datasets.
    classes: Sequence[str] = ()

    def plot(
        self, 
        sample: Sample, 
        show_titles: bool = True, 
        suptitle: str | None = None,
        alpha: float | None = None
    ) -> Figure:
        """Plot a sample from the dataset.

        Args:
            sample: A sample returned by :meth:`NonGeoDataset.__getitem__`.
            show_titles: Flag indicating whether to show titles above each panel.
            suptitle: Optional string to use as a suptitle.
            alpha: Optional float to set the transparency of the mask.

        Returns:
            A matplotlib Figure with the rendered sample.

        Raises:
            RGBBandsMissingError: If *bands* does not include all RGB bands.

        .. versionadded:: 0.11
        """
        if alpha is not None and (alpha < 0 or alpha > 1):
            raise ValueError('alpha must be between 0 and 1')

        rgb_indices = []
        for band in self.rgb_bands:
            if band in self.bands:
                rgb_indices.append(self.bands.index(band))
            else:
                raise RGBBandsMissingError()

        # Static -> time series
        images = sample['image']
        if sample['image'].dim() == 3:
            images = torch.unsqueeze(images, dim=0)

        ncols = len(images)
        if 'mask' in sample:
            if alpha is None:
                ncols += 1
                if 'prediction' in sample:
                    ncols += 1
            elif 'prediction' in sample:
                ncols += 1

        fig, ax = plt.subplots(ncols=ncols, squeeze=False)

        # Label
        title = 'Image'
        if 'label' in sample:
            if sample['label'].dim() == 0:
                # Multiclass classification
                label = self.classes[int(sample['label'].item())]
                if 'prediction' in sample:
                    prediction = self.classes[int(sample['prediction'].item())]
            else:
                # Multilabel classification
                label = sample['label'].numpy().nonzero()[0]
                if 'prediction' in sample:
                    prediction = sample['prediction'].numpy().nonzero()[0]

            title = f'Label: {label}'
            if 'prediction' in sample:
                title += f'\nPrediction: {prediction}'

        # Image
        if self.rgb_bands:
            images = images[:, rgb_indices]
            if set(self.rgb_bands) <= {'VV', 'VH', 'HH', 'HV'}:
                # SAR
                vv = images[:, 0]
                vh = images[:, 1]
                images = torch.stack([vv, vh, (vv + vh) / 2], dim=1)

        images = quantile_normalization(images)
        images = rearrange(images, 't c h w -> t h w c')
        for i in range(len(images)):
            ax[0, i].imshow(images[i])
            ax[0, i].axis('off')
            if show_titles:
                ax[0, i].set_title(title)

        # Mask
        if 'mask' in sample:
            kwargs: dict[str, Any] = {'cmap': self.cmap}
            if self.classes:
                # Semantic segmentation
                kwargs |= {
                    'vmin': 0,
                    'vmax': len(self.classes) - 1,
                    'interpolation': 'none',
                }
            mask = sample['mask']
            if alpha is None:
                ax[0, i + 1].imshow(mask, **kwargs)
                ax[0, i + 1].axis('off')
                if show_titles:
                    ax[0, i + 1].set_title('Mask')

                if 'prediction' in sample:
                    prediction = sample['prediction']
                    ax[0, i + 2].imshow(prediction, **kwargs)
                    ax[0, i + 2].axis('off')
                    if show_titles:
                        ax[0, i + 2].set_title('Prediction')
            else:
                ax[0, i].imshow(mask, alpha=alpha, **kwargs)
                ax[0, i].axis('off')
                if show_titles:
                    ax[0, i].set_title('Ground Truth')

                if 'prediction' in sample:
                    prediction = sample['prediction']
                    ax[0, i + 1].imshow(images[i])
                    ax[0, i + 1].imshow(prediction, alpha=alpha, **kwargs)
                    ax[0, i + 1].axis('off')
                    if show_titles:
                        ax[0, i + 1].set_title('Prediction')

        if suptitle is not None:
            fig.suptitle(suptitle)

        fig.tight_layout()

        return fig
