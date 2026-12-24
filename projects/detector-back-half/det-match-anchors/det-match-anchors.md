## Why some anchors are ignored

RetinaNet labels anchors with IoU at least 0.5 as foreground, below 0.4 as background, and ignores the band in between. Faster R-CNN's proposal network uses 0.7 and 0.3. In both, anchors that partly cover an object are left out so the classifier only learns from clear examples.

## Low-quality matches

Faster R-CNN also makes the anchor with the highest IoU for each object positive, because otherwise some objects would have no positive anchor at all. Without this rule, small objects in particular would be invisible to training.

## The imbalance this creates

A typical image gives thousands of background anchors and a handful of positives. RetinaNet's focal loss down-weights the easy background anchors so they do not swamp the few positives.