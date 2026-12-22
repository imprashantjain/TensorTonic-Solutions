import math
import torch


def decode_boxes(
    deltas: torch.Tensor,
    anchors: torch.Tensor,
    weights: list[float],
    image_width: int,
    image_height: int
) -> torch.Tensor:

    x1 = anchors[:, 0]
    y1 = anchors[:, 1]
    x2 = anchors[:, 2]
    y2 = anchors[:, 3]

    acx = (x1 + x2) / 2
    acy = (y1 + y2) / 2

    acw = x2 - x1
    ach = y2 - y1

    dx = deltas[:, 0] / weights[0]
    dy = deltas[:, 1] / weights[1]
    dw = deltas[:, 2] / weights[2]
    dh = deltas[:, 3] / weights[3]

    dw = torch.clamp(dw, max=math.log(1000.0 / 16))
    dh = torch.clamp(dh, max=math.log(1000.0 / 16))

    new_acx = acx + dx * acw
    new_acy = acy + dy * ach

    new_wid = acw * torch.exp(dw)
    new_h = ach * torch.exp(dh)

    new_x1 = new_acx - new_wid / 2
    new_y1 = new_acy - new_h / 2
    new_x2 = new_acx + new_wid / 2
    new_y2 = new_acy + new_h / 2

    new_x1 = torch.clamp(new_x1, min=0, max=image_width)
    new_y1 = torch.clamp(new_y1, min=0, max=image_height)
    new_x2 = torch.clamp(new_x2, min=0, max=image_width)
    new_y2 = torch.clamp(new_y2, min=0, max=image_height)

    decoded_boxes = torch.stack(
        [new_x1, new_y1, new_x2, new_y2],
        dim=1
    )

    return decoded_boxes.to(torch.float64)