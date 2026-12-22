
import torch

def pairwise_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor, box_format: str) -> torch.Tensor:

    if box_format == "xywh":
        x1 = boxes_a[:, 0]
        y1 = boxes_a[:, 1]
        w = boxes_a[:, 2]
        h = boxes_a[:, 3]

        x2 = x1 + w
        y2 = y1 + h

        boxes_a = torch.stack([x1, y1, x2, y2], dim=1)

        x1 = boxes_b[:, 0]
        y1 = boxes_b[:, 1]
        w = boxes_b[:, 2]
        h = boxes_b[:, 3]

        x2 = x1 + w
        y2 = y1 + h

        boxes_b = torch.stack([x1, y1, x2, y2], dim=1)

    if box_format == "cxcywh":
        cx = boxes_a[:, 0]
        cy = boxes_a[:, 1]
        w = boxes_a[:, 2]
        h = boxes_a[:, 3]

        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        boxes_a = torch.stack([x1, y1, x2, y2], dim=1)

        cx = boxes_b[:, 0]
        cy = boxes_b[:, 1]
        w = boxes_b[:, 2]
        h = boxes_b[:, 3]

        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        boxes_b = torch.stack([x1, y1, x2, y2], dim=1)

    ix1 = torch.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = torch.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])

    ix2 = torch.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = torch.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    width = torch.clamp(ix2 - ix1, min=0)
    height = torch.clamp(iy2 - iy1, min=0)

    common_area = width * height

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    union_area = area_a[:, None] + area_b[None, :] - common_area

    iou = torch.where(union_area > 0, common_area / union_area.clamp(min=1e-12), 0.0)

    return iou

