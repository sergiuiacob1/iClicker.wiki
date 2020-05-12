# The idea
Using [this paper](https://arxiv.org/pdf/1805.01760.pdf) as inspiration, I'll try to develop a similar CNN architecture that, given an eye image, will output a heatmap which showcases the position of the eye center.

# Dataset
The dataset used was the [crowdpupil dataset](http://cs.uef.fi/pupoint/), containing `663` images of eyes, along with the position of the eye centers. Based on that data, I build a corresponding heatmap for each image.

# Network architecture
I started by experimenting with Autoencoders and I managed to reconstruct a given heatmap. This part of the network works fine.
Examples: ...to be inserted...

Afterwards, I added 2 other parts: one that takes the eye image as input and generates feature maps, and one that takes those feature maps and generates the heatmap. Afterwards, I placed the autoencoder part at the end and tried to build these heatmaps.

## Initial results
```python
# Step 2. Build the CNN architecture. Input: eye image. Output: heatmap.
import torch.nn as nn
import torch.nn.functional as F

# define the NN architecture
class MyCNN(nn.Module):
    def __init__(self):
        super(MyCNN, self).__init__()
        ## shared layers
        # pooling layer to reduce x-y dims by two; kernel and stride of 2
        self.pool_2_2 = nn.MaxPool2d(2, 2)
        
        ## first part: from image -> feature maps
        self.conv1_1 = nn.Conv2d(1, 128, 3, padding=2)
        self.conv1_2 = nn.Conv2d(128, 64, 3, padding=2)
        self.conv1_3 = nn.Conv2d(64, 32, 3, padding=2)
        
        ## second part: from feature maps -> heatmap
        self.conv2_1 = nn.Conv2d(32, 16, 2, padding=1)
        self.conv2_2 = nn.Conv2d(16, 4, 3, padding=2)
        self.dropout2_1 = nn.Dropout(p=0.5)
        self.conv2_3 = nn.Conv2d(4, 1, 3, padding=2)
        # now construct the heatmap to have the same shape as the input image
        self.t_conv2_1 = nn.ConvTranspose2d(1, 4, 3, padding=2)
        self.t_conv2_2 = nn.ConvTranspose2d(4, 16, 3, padding=2)
        self.t_conv2_3 = nn.ConvTranspose2d(16, 32, 2, padding=1)
        self.t_conv2_4 = nn.ConvTranspose2d(32, 1, 3, padding=4)

        
        ## third part: from heatmap -> heatmap
        # conv layer (depth from 1 --> 16), 3x3 kernels
        self.conv3_1 = nn.Conv2d(1, 16, 3, padding=1)  
        # conv layer (depth from 16 --> 4), 3x3 kernels
        self.conv3_2 = nn.Conv2d(16, 4, 3, padding=1)
        
        ## decoder layers ##
        ## a kernel of 2 and a stride of 2 will increase the spatial dims by 2
        self.t_conv1 = nn.ConvTranspose2d(4, 16, 2, stride=2)
        self.t_conv2 = nn.ConvTranspose2d(16, 1, 2, stride=2)


    def forward(self, x):
        ## first part: image -> feature maps
        x = F.relu(self.conv1_1(x))
        x = F.relu(self.conv1_2(x))
        x = F.relu(self.conv1_3(x))
#         x = self.pool_2_2(x)
#         print (x.shape)
        
        ## second part: feature maps -> heatmap
        x = F.relu(self.conv2_1(x))
        x = F.relu(self.conv2_2(x))
        x = self.dropout2_1(x)
        x = F.relu(self.conv2_3(x))
        
        # apply transpose convolution, to make the heatmap have the same shape as the input image
        x = F.relu(self.t_conv2_1(x))
        x = F.relu(self.t_conv2_2(x))
        x = F.relu(self.t_conv2_3(x))
        x = F.relu(self.t_conv2_4(x))
        
        ## third part: autoencoder
        ## encode ##
        # add hidden layers with relu activation function
        # and maxpooling after
        x = F.relu(self.conv3_1(x))
        x = self.pool_2_2(x)
        # add second hidden layer
        x = F.relu(self.conv3_2(x))
        x = self.pool_2_2(x)  # compressed representation
        
        ## decode ##
        # add transpose conv layers, with relu activation function
        x = F.relu(self.t_conv1(x))
        # output layer (with sigmoid for scaling from 0 to 1)
        x = F.sigmoid(self.t_conv2(x))
                
        return x
```

With this network architecture, I simply can't get the MSE loss below `0.15`. The networks learns to make all of the heatmaps black, to minimize the loss, without making white the part of the heatmap corresponding to the eye center.
I also tried different learning rates, as well as an adaptive one (decreasing it as epochs pass), but the network simply won't learn anything else than making the whole picture black.