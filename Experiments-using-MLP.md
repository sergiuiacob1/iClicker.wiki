# What do the predictions consist in?
For starters, I'm trying to predict at which portion of the screen the user is looking at. Top-left, top-right, center, bottom-right etc.

# Configuring the grid size
To be able to see the predictions, I defined a **grid** which I placed on top of the screen.
To be able to make and document multiple experiments, I made the grid's size configurable.

<center>

| Grid size 2x2 | Grid size 3x3 | Grid size 4x4 |
|---|---|---|
| <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/grid_2_2.png" width="250"/> | <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/grid_3_3.png" width="250"/> | <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/grid_4_4.png" width="250"/> |

</center>

# First architecture

```python
model = Sequential([
        Dense(100, input_shape=(n,), kernel_initializer='glorot_uniform'),
        Dropout(0.5),
        ReLU(),
        Dense(128, kernel_initializer='glorot_uniform'),
        Dropout(0.5),
        ReLU(),
        Dense(64, kernel_initializer='glorot_uniform'),
        # Dropout(0.5),
        ReLU(),
        Dense(Config.grid_size * Config.grid_size, activation='softmax')
    ])
```

The loss used was the Categorical Crossentropy loss and, depending on the grid size, we are trying to predict either `4`, `9` or `16` classes.

# Processing data

For the MLPs, I used the thresholded eyes to train this data. This is how the data is processed:

<img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/threshold_process.png" width="250"/>

From the original image, I extract the eyes, I merge them then I apply a threshold to obtain a black and white image. The images were also normalised.

Each image was then labeled with a cell number, corresponding to which cell the user was looking on the given grid. We will try to predict that cell number.

# Experiment using corner data, thresholded merged eyes

**!!Important!!** For these tests, I only chose data that was close to the corners. That is, I only chose the images that correspond to the corner cells.

## Results
Please note that for the following results, data sets were split into 80% train data and 20% test data.
Each eye was resized to `60px` by `30px` then they were merged horizontally, forming a `120px` by `30px` black and white image.

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Batch size | Evolution graph | Predicting |
| :-----------------: | :----------------------: | :---------: | :------------: | :------: | :---------: | :----------: | :---------------: | :----------: |
| 1 | MLP on thresholded eyes, each eye 60x30 pixels. Only used corner data. | 2 | 2730 | 300 | Adam | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_1.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/mlp_2_merged_thresholded_eyes_30_60.gif]] |
| 2 | MLP on thresholded eyes, each eye 60x30 pixels. Only used corner data. | 3 | 1247 | 300 | Adam | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_2.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/mlp_3_merged_thresholded_eyes_30_60.gif]] |
| 3 | MLP on thresholded eyes, each eye 60x30 pixels. Only used corner data. | 4 | 711 | 300 | Adam | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_3.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/mlp_4_merged_thresholded_eyes_30_60.gif]] |

## Commentary on results
For the experiment number `1`, we can clearly see that when I open my eye more, the network is able to predict more accurately the cell in which I'm looking.

Trying to predict with the model from experiment number '2' isn't great. When I'm looking at the top-left part of the screen, it will predict cell number `0` or `1`, and when I'm looking on the bottom right part, it predicts cell `5` or `8`, but overall it is not usable.

Finally, on a 4x4 grid, things are unstable, again. I only managed to get the network to correctly predict when I'm looking at cell number `7` or `11`.
