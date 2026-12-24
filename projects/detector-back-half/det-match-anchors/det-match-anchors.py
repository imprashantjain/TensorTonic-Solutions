import torch


def match_anchors(anchors: torch.Tensor, gt_boxes: torch.Tensor, high_threshold: float, low_threshold: float, allow_low_quality: bool) -> torch.Tensor:
    """
    Returns one int64 label per anchor: an object index, -1 for background, or -2 for ignored.
    """

    A = len(anchors)
    G = len(gt_boxes)

    labels = torch.full(
        (A,), -2, dtype=torch.int64, device=anchors.device
    )

    if G == 0:
        return torch.full(
            (A,), -1, dtype=torch.int64, device=anchors.device
        )

    ax1 = anchors[:, 0:1]
    ay1 = anchors[:, 1:2]
    ax2 = anchors[:, 2:3]
    ay2 = anchors[:, 3:4]

    gx1 = gt_boxes[:, 0].unsqueeze(0)
    gy1 = gt_boxes[:, 1].unsqueeze(0)
    gx2 = gt_boxes[:, 2].unsqueeze(0)
    gy2 = gt_boxes[:, 3].unsqueeze(0)

    ix1 = torch.maximum(ax1, gx1)
    iy1 = torch.maximum(ay1, gy1)
    ix2 = torch.minimum(ax2, gx2)
    iy2 = torch.minimum(ay2, gy2)

    width = torch.clamp(ix2 - ix1, min=0)
    height = torch.clamp(iy2 - iy1, min=0)

    intersection = width * height

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (gx2 - gx1) * (gy2 - gy1)

    union = area_a + area_b - intersection

    ious = intersection / torch.clamp(union, min=1e-12)

    best_iou, best_gt = torch.max(ious, dim=1)

    for i in range(A):
        if best_iou[i] >= high_threshold:
            labels[i] = best_gt[i]

        elif best_iou[i] < low_threshold:
            labels[i] = -1

    if allow_low_quality:
        for j in range(G):
            max_iou = torch.max(ious[:, j])

            if max_iou > 0:
                for i in range(A):
                    if ious[i, j] == max_iou:
                        labels[i] = best_gt[i]

    return labels
