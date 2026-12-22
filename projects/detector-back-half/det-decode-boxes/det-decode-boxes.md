## Why offsets instead of corners

R-CNN introduced the parameterization used here, and Faster R-CNN applied it to anchors. The centre moves by a fraction of the anchor's size, and the size is scaled on a log scale. The same numbers then work for every anchor size, and a prediction of all zeros means the anchor was already right.

## What the weights do

Common Fast and Faster R-CNN implementations, such as Detectron and torchvision, multiply the training targets by (10, 10, 5, 5), which is the same as dividing by typical spreads of 0.1 and 0.2, so the four offsets have similar ranges. Decoding divides by the same weights to undo exactly what encoding did; using different weights in the two places shifts and resizes every box.

## The classic decoding bug

Using the anchor's top left corner as its centre still produces boxes of the right size, just shifted up and left by half the anchor's width and height. The detector looks almost right in pictures while its scores at strict IoU thresholds collapse.