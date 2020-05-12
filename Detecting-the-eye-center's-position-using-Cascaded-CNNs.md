# The idea
Using [this paper](https://arxiv.org/pdf/1805.01760.pdf) as inspiration, I'll try to develop a similar CNN architecture that, given an eye image, will output a heatmap which showcases the position of the eye center.

# Dataset
The dataset used was the [crowdpupil dataset](http://cs.uef.fi/pupoint/), containing `663` images of eyes, along with the position of the eye centers. Based on that data, I build a corresponding heatmap for each image.

# Network architecture
I started by experimenting with Autoencoders and I managed to reconstruct a given heatmap. This part of the network works fine.
Examples: ...to be inserted...

Afterwards, I added 2 other parts: one that takes the eye image as input and generates feature maps, and one that takes those feature maps and generates the heatmap. Afterwards, I placed the autoencoder part at the end and tried to build these heatmaps.

## Initial results
