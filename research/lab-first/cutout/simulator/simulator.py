"""CPU inference for the released RClicks MSCAN-B + LightHamHead checkpoint.

Operations follow the linked RClicks and OpenMMLab sources in README.md.
Loads the original state dict directly, without the training stack.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class ClickSimulator:
    def __init__(self, weights):
        self.params = torch.load(weights, map_location="cpu", weights_only=True)

    def conv(self, x, path, stride=1):
        weight = self.params[path + ".weight"]
        kernel_h, kernel_w = weight.shape[2:]
        return F.conv2d(
            x,
            weight,
            self.params.get(path + ".bias"),
            stride=stride,
            padding=(kernel_h // 2, kernel_w // 2),
            groups=x.shape[1] // weight.shape[1],
        )

    def bn(self, x, path):
        return F.batch_norm(
            x,
            self.params[path + ".running_mean"],
            self.params[path + ".running_var"],
            self.params[path + ".weight"],
            self.params[path + ".bias"],
        )

    def group_conv(self, x, path):
        x = self.conv(x, path + ".conv")
        return F.group_norm(
            x, 32, self.params[path + ".gn.weight"], self.params[path + ".gn.bias"]
        )

    def stem(self, image, mask):
        # Before any correction, the foreground and remaining error coincide.
        hint = torch.cat((mask, mask), dim=1)
        hint = F.relu(self.conv(hint, "maps_transform.0"))
        hint = F.relu(self.conv(hint, "maps_transform.2", 2))
        hint = (
            self.conv(hint, "maps_transform.4", 2)
            * self.params["maps_transform.5.scale"].abs()
        )
        prefix = "encoder_decoder.backbone.patch_embed1.proj."
        x = F.gelu(self.bn(self.conv(image, prefix + "0", 2), prefix + "1"))
        return self.bn(self.conv(x, prefix + "3", 2), prefix + "4") + hint

    def block(self, x, root):
        shortcut = self.bn(x, root + ".norm1")
        queries = F.gelu(self.conv(shortcut, root + ".attn.proj_1"))
        prefix = root + ".attn.spatial_gating_unit.conv"
        local = self.conv(queries, prefix + "0")
        scales = local
        for i in range(3):
            horizontal = self.conv(local, prefix + str(i) + "_1")
            scales = scales + self.conv(horizontal, prefix + str(i) + "_2")
        attention = self.conv(scales, prefix + "3") * queries
        residual = shortcut + self.conv(attention, root + ".attn.proj_2")
        x = x + self.params[root + ".layer_scale_1"][:, None, None] * residual
        features = self.conv(self.bn(x, root + ".norm2"), root + ".mlp.fc1")
        features = F.gelu(self.conv(features, root + ".mlp.dwconv"))
        residual = self.conv(features, root + ".mlp.fc2")
        return x + self.params[root + ".layer_scale_2"][:, None, None] * residual

    def backbone(self, x):
        layers = []
        prefix = "encoder_decoder.backbone."
        for level, depth in enumerate([3, 3, 12, 3], 1):
            if level > 1:
                proj = prefix + f"patch_embed{level}"
                x = self.bn(self.conv(x, proj + ".proj", 2), proj + ".norm")
            for block in range(depth):
                x = self.block(x, prefix + f"block{level}.{block}")
            norm = prefix + f"norm{level}"
            x = F.layer_norm(
                x.permute(0, 2, 3, 1),
                (x.shape[1],),
                self.params[norm + ".weight"],
                self.params[norm + ".bias"],
            )
            x = x.permute(0, 3, 1, 2).contiguous()
            layers.append(x)
        return layers

    def decompose(self, x, path):
        # Rank-16 nonnegative matrix factorization from the stored bases.
        bases = self.params[path + ".bases"]
        image = x.flatten(2)
        pixels = image.transpose(1, 2)
        coeff = (pixels @ bases).softmax(dim=-1)
        for step in range(8):
            gram = bases.transpose(1, 2) @ bases
            coeff = coeff * (pixels @ bases) / (coeff @ gram + 1e-6)
            if step < 7:
                gram = coeff.transpose(1, 2) @ coeff
                bases = bases * (image @ coeff) / (bases @ gram + 1e-6)
        return (bases @ coeff.transpose(1, 2)).reshape_as(x)

    def decode(self, layers):
        size = layers[0].shape[2:]
        levels = [
            F.interpolate(x, size, mode="bilinear", align_corners=False) for x in layers
        ]
        prefix = "encoder_decoder.decode_head.0."
        x = F.relu(self.group_conv(torch.cat(levels, dim=1), prefix + "squeeze"))
        ham = prefix + "hamburger."
        view = F.relu(self.conv(x, ham + "ham_in.conv"))
        view = self.decompose(view, ham + "ham")
        x = F.relu(x + self.group_conv(view, ham + "ham_out"))
        x = F.relu(self.group_conv(x, prefix + "align"))
        return self.conv(x, prefix + "conv_seg")

    @torch.inference_mode()
    def heatmap(self, rgb, mask):
        size = 416
        height, width = mask.shape
        longest = max(height, width)
        h, w = height * size // longest, width * size // longest
        top, left = (size - h) // 2, (size - w) // 2

        def pad(array):
            array = cv2.resize(array, (w, h))
            array = cv2.copyMakeBorder(
                array,
                top,
                size - h - top,
                left,
                size - w - left,
                borderType=cv2.BORDER_CONSTANT,
                value=0,
            )
            tensor = torch.from_numpy(array)
            return tensor.reshape(size, size, -1).permute(2, 0, 1).unsqueeze(0)

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = pad((rgb.astype(np.float32) / 255.0 - mean) * (1.0 / std))
        features = self.stem(image, pad(mask.astype(np.float32)))
        output = self.decode(self.backbone(features))
        logits = F.interpolate(
            output, (size, size), mode="bilinear", align_corners=True
        )
        density = (logits - logits.min()) / (logits.max() - logits.min() + 1e-8)
        density = density[:, :, top : top + h, left : left + w]
        return F.interpolate(
            density, (height, width), mode="bilinear", align_corners=False
        )[0, 0].numpy()
