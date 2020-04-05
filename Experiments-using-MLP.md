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

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | MLP on thresholded eyes, each eye 60x30 pixels. Only used corner data. | 2 | 2730 | 300 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_1.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/mlp_2_merged_thresholded_eyes_30_60.gif]] |
| 2 | MLP on thresholded eyes, each eye 60x30 pixels. Only used corner data. | 3 | 1247 | 300 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_2.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/mlp_3_merged_thresholded_eyes_30_60.gif]] |
| 3 | MLP on thresholded eyes, each eye 60x30 pixels. Only used corner data. | 4 | 711 | 300 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_3.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/mlp_4_merged_thresholded_eyes_30_60.gif]] |

## Commentary on results
For the experiment number `1`, we can clearly see that when I open my eye more, the network is able to predict more accurately the cell in which I'm looking.

Trying to predict with the model from experiment number '2' isn't great. When I'm looking at the top-left part of the screen, it will predict cell number `0` or `1`, and when I'm looking on the bottom right part, it predicts cell `5` or `8`, but overall it is not usable.

Finally, on a 4x4 grid, things are unstable, again. I only managed to get the network to correctly predict when I'm looking at cell number `7` or `11`.

# Experimenting using all data on thresholded images

I wanted to see how the results would look if I'd use all the data, not just the images corresponding to the corner cells. I won't be making the experiment for a grid size of 2x2 because the results would be the same as above, of course (corner data = all data, in that case).

## Results

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | MLP on thresholded eyes, each eye 60x30 pixels. Used all data. | 3 | 2736 | 300 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_4.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/mlp_3_merged_thresholded_eyes_30_60_all_data.gif]] |

## Commentary on results

The results from experiment `4` aren't very promising. First of all, from a point on, the test loss starts increasing significantly (therefore the test accuracy decreases). Also, we can see signs of overfit by looking at the graph. When using this model to predict where the user is looking, the results aren't good. It sometimes correctly predicts the cell number `7`, but that's about it.

I didn't make the experiment for a grid of 4x4 because I expected the results to be horrendous.

# Second architecture

Looking at experiment `4`, I wanted to reduce the overfitting, so I introduced L2 regularizing:
```python
model = Sequential([
        Dense(100, input_shape=(n,), kernel_initializer='glorot_uniform',
              kernel_regularizer=regularizers.l2(0.01)),
        Dropout(0.5),
        ReLU(),
        Dense(128, kernel_initializer='glorot_uniform',
              kernel_regularizer=regularizers.l2(0.01)),
        Dropout(0.5),
        ReLU(),
        Dense(64, kernel_initializer='glorot_uniform',
              kernel_regularizer=regularizers.l2(0.01)),
        ReLU(),
        Dense(Config.grid_size * Config.grid_size, activation='softmax')
])
```

## Results
| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5 | MLP on thresholded eyes, each eye 60x30 pixels. Used all data. | 3 | 2736 | 300 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_5.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/mlp_3_merged_thresholded_eyes_30_60_all_data_regularized.gif]] |
| 6 | MLP on thresholded eyes, each eye 60x30 pixels. Used all data. | 4 | 2736 | 300 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_6.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/mlp_4_merged_thresholded_eyes_30_60_all_data_regularized.gif]] |

## Commentary on results
For experiments `5` and `6`, we can indeed see that we reduced a bit the overfit, by looking at the graphs. The accuracies are worse when using regularizers, but, surprisingly, when using the models to predict, they are able to discern better when I'm looking.